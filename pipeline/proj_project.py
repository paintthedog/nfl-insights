"""Project Week N player stats, fantasy points and outcome ranges. Writes proj_<season>_wk<week>.json."""
import json, pickle
import numpy as np, pandas as pd
import proj_model as P, injuries as J

SEASON, WEEK = int(__import__("os").environ.get("NFL_SEASON", 2026)), int(__import__("os").environ.get("NFL_WEEK", 5))

pbp = P.load()
sched = pd.read_parquet("data/sched.parquet")
players = pd.read_parquet("data/players.parquet", columns=["gsis_id", "display_name", "position"])
td = pd.read_csv(f"td_props_{SEASON}_wk{WEEK}.csv")          # player pool + TD rates (already team-scaled)
ints = pd.read_csv(f"int_props_{SEASON}_wk{WEEK}.csv")[["passer_player_id", "exp_ints"]]

pred = td[["game_id", "posteam", "pid"]].copy()
pred["gameday"] = pd.to_datetime(pred.game_id.map(sched.set_index("game_id").gameday))
pred["season"], pred["week"] = SEASON, WEEK
try:   # this week's regular OL starters ruled Out (ol_missing_wk4.csv, built from the injury report)
    _olm = pd.read_csv(f"ol_missing_wk{WEEK}.csv").set_index("team").ol_missing_pred
    pred["ol_missing"] = pred.posteam.map(_olm).fillna(0.0)
except FileNotFoundError:
    pred["ol_missing"] = 0.0

d = P.build(pbp, sched, players, predict_rows=pred)
# next-man-up backs added by td_project have no usage history; give them their seeded role and position-average efficiency
_seeded = set(td[td.get("seeded", 0) == 1].pid) if "seeded" in td else set()
if _seeded:
    m = d._pred & d.pid.isin(_seeded)
    d.loc[m, "pr_car_sh"] = 0.12; d.loc[m, "pr_tgt_sh"] = 0.04; d.loc[m, "pr_ay_sh"] = 0.0
    d.loc[m, "pr_snap"] = 0.35; d.loc[m, "last_snap"] = 0.35
    for c in [c for c in d.columns if c.startswith("ds_")]: d.loc[m, c] = d.loc[m, c].fillna(0.0)
    print("seeded next-man-up:", d.loc[m, "pid"].tolist())
# lead back (Oct 18): the overrides' "lead_back": {"TEAM": [name, share]} sets a known back's share of the team's backfield
# carries and the rest of the backs scale down; the same role fact td_project applies to touchdowns
try:
    import json as _json
    _lb = _json.load(open(f"news_overrides_wk{WEEK}.json")).get("lead_back", {}) or {}
    for _tm, (_nm, _sh) in _lb.items():
        _ids = td[(td.posteam == _tm) if "posteam" in td else (td.team == _tm)] if False else None
        _pid = players[players.display_name.str.lower() == _nm.lower()].gsis_id
        # Nov 24: two players can share a name (two Kaleb Johnsons); take the one in this team's pool
        _inpool = [x for x in _pid if (d._pred & (d.posteam == _tm) & (d.pid == x)).any()]
        _pid = _inpool[0] if _inpool else (_pid.iloc[0] if len(_pid) else None)
        _me = d._pred & (d.posteam == _tm) & (d.pid == _pid); _m = d._pred & (d.posteam == _tm) & d.pos.isin(["RB", "FB"]) & (d.pid != _pid)
        if _pid is None or not _me.any(): print("lead_back (proj): not in pool", _tm, _nm); continue
        _tot = d.loc[_m, "pr_car_sh"].fillna(0).sum() + d.loc[_me, "pr_car_sh"].fillna(0).sum(); _rest = d.loc[_m, "pr_car_sh"].fillna(0).sum()
        d.loc[_me, "pr_car_sh"] = _tot * _sh
        if _rest > 0: d.loc[_m, "pr_car_sh"] = d.loc[_m, "pr_car_sh"].fillna(0) * (_tot * (1 - _sh) / _rest)
        d.loc[_me, "pr_snap"] = np.maximum(d.loc[_me, "pr_snap"].fillna(0), 0.6); d.loc[_me, "last_snap"] = np.maximum(d.loc[_me, "last_snap"].fillna(0), 0.6)
        print("lead_back (proj):", _tm, _nm, f"{_sh:.0%} of {_tot:.2f} carry share")
except FileNotFoundError:
    pass
pm = P.position_means(d)
d = P.efficiency(d, pm)
if _seeded:
    m = d._pred & d.pid.isin(_seeded)
    d.loc[m, "l_snap"] = np.log(0.35); d.loc[m, "snap_dn"] = 0.0
    d.loc[m, "l_wopr"] = np.log(1.5 * 0.04 + 0.01)
hist = d[~d._pred]
va, vc = P.fit_volume(hist.drop_duplicates(["game_id", "posteam"]))
hist = P.raw_projection(hist.copy(), va, vc)
cal = P.fit_calibration(hist[hist.pr_n >= 1])
f = P.raw_projection(d[d._pred].copy(), va, vc)
f = P.apply_calibration(f, cal)

# ---- quarterbacks: only the ones the TD/news layer lists for this game (the starter, or both in an uncertain-starter mix).
#      A benched or replaced starter keeps a pool row from his recent dropbacks; left in, his team got two full passing lines.
_qb_ok = set(td[td.pos == "QB"].pid) if "pos" in td else set(td.pid)
_drop = f[(f.pos == "QB") & ~f.pid.isin(_qb_ok)]
if len(_drop): print("dropped non-starting QBs:", _drop[["posteam", "pid"]].values.tolist())
f = f[(f.pos != "QB") | f.pid.isin(_qb_ok)].copy()
# ---- injuries: returning players are eased back in; Questionable players sit some of the time (the simulation plays that out)
_inj = td.drop_duplicates("pid").set_index("pid")
f["p_play"] = f.pid.map(_inj.p_play).fillna(1.0); f["back_mult"] = f.pid.map(_inj.back_mult).fillna(1.0)
# Nov 19: a news lead_back is not eased back in (td_project does the same); the hand-set share is his role this week.
_lb_pid = {players[players.display_name.str.lower() == _n.lower()].gsis_id.iloc[0] for _n, _s in (_lb.values() if "_lb" in dir() else [])
           if (players.display_name.str.lower() == _n.lower()).any()}
f.loc[f.pid.isin(_lb_pid), "back_mult"] = 1.0
# Nov 3 (replay test, ADOPTED; P_ACTIVE=0 turns it off): a listed non-QB with no injury designation is still sometimes a healthy scratch or
# never sees the field (replay 2024: 66% took a snap when his last-game snap share was under 10%, 88% at 10-20%). P_ACTIVE folds
# that chance into the share-out and the simulation (the shown p_play and "if he plays" numbers are unchanged).
if __import__("os").environ.get("P_ACTIVE", "1") == "1":
    _ls = f.last_snap.fillna(f.pr_snap).fillna(0.0) if "last_snap" in f else pd.Series(0.5, index=f.index)
    _pa = np.select([_ls <= 0.1, _ls <= 0.2, _ls <= 0.3, _ls <= 0.45, _ls <= 0.6], [0.66, 0.88, 0.90, 0.96, 0.97], 0.99)
    _m = (f.pos != "QB") & (f.p_play >= 0.99)
    f.loc[_m, "p_play"] = f.loc[_m, "p_play"] * _pa[_m.to_numpy()]
# Nov 3 (replay test): quarterback rushing ran ~11% high in the replay (2024 act/proj 0.89 carries, 0.90 yards)
_QBR = float(__import__("os").environ.get("QB_RUSH_MULT", 0.9))   # ADOPTED Nov 3 (replay: QB rush MAE -3%, lean -2.3 -> -1.0 yds)
if _QBR != 1.0:
    for c in ["p_car", "p_rush_yds", "p_rush_1d"]: f.loc[f.pos == "QB", c] = f.loc[f.pos == "QB", c] * _QBR
# ---- success rate + pace layer (sr_adjust.py; backtested Oct 16): small multipliers on top of the calibrated projection,
#      applied before the team totals below, so receivers' shifts redistribute shares and QB shifts flow to his receivers
import sr_adjust as SR
_F = SR.features(sched)
_h = P.apply_calibration(hist[(hist.season >= 2019) & (hist.pr_n >= 1)].copy(), cal)
_h = _h[(_h.pos != "QB") | _h.qb_start.astype(bool)] if "qb_start" in _h else _h
_M = SR.fit(SR.attach(_h, _F))
_before = f[["p_pass_yds", "p_tgt", "p_rec_yds"]].copy()
f = SR.apply(SR.attach(f, _F, pred=True), _M)
print("success-rate layer: median |change| pass_yds %.1f%%, tgt %.1f%%, rec_yds %.1f%%" % tuple(
    (np.abs(f[c].to_numpy() / _before[c].to_numpy() - 1)[_before[c].to_numpy() > 0.5]).mean() * 100 for c in ["p_pass_yds", "p_tgt", "p_rec_yds"]))
REC_S, RUSH_S = ["p_tgt", "p_rec", "p_rec_yds", "p_rec_1d"], ["p_car", "p_rush_yds", "p_rush_1d"]
nq = f.pos != "QB"
for c in REC_S + RUSH_S:
    f.loc[nq, c] = f.loc[nq, c] * f.loc[nq, "back_mult"]
# Nov 3 (replay test, TEST_LEDGER): share concentration within a team before the team totals. Each non-QB's rushing line is
# multiplied by (carries / team median)^(K-1); the team totals below then put the volume back, so K > 1 moves carries from fringe
# backs to the regulars without changing any team total. Replay 2024-25: K = 1.4 for carries (RB carries MAE -7%, rush yds -2.5%,
# with sim_model.CAR_OVERDISP 5.0 so rushing ceilings stay ~11%). Receiving stays at 1.0 (tested 1.3: no RMSE gain, ceilings slip).
# Nov 14 (replay 2024-25, TEST_LEDGER): receiving K 1.0 -> 1.1. Regular pass catchers (4-8 targets) ran 4-8% under and fringe players
# 25% over, which is why "70%" catches legs hit 74%. K 1.1: catches MAE -1%, RMSE down or flat both seasons, 70% legs hit 72%.
# K 1.15 over-projects the 8+ target players (0.93), so 1.1.
# Teams with a news lead_back are skipped: that share is already set by hand.
SHARE_K = {"rec": float(__import__("os").environ.get("SHARE_K_REC", 1.1)), "car": float(__import__("os").environ.get("SHARE_K_CAR", 1.4))}
_lb_teams = set(_lb) if "_lb" in dir() else set()
# Nov 14: the carry concentration is worked out among a team's running backs only. Done over every non-QB it took the receivers'
# few carries too (a WR's end-around share was cut to about half of what happens; replay, TEST_LEDGER).
CAR_RB_ONLY = __import__("os").environ.get("SHARE_K_CAR_RB_ONLY", "1") == "1"
for _k, _base, _cols in (("rec", "p_tgt", REC_S), ("car", "p_car", RUSH_S)):
    if SHARE_K[_k] != 1.0:
        _sel = nq & ~f.posteam.isin(_lb_teams if _k == "car" else set())
        if _k == "car" and CAR_RB_ONLY: _sel = _sel & (f.pos == "RB")
        _b = f.loc[_sel, _base].clip(lower=0.05); _mult = (_b / _b.groupby(f.loc[_sel, "posteam"]).transform("median")) ** (SHARE_K[_k] - 1)
        _old = {c: (f.loc[_sel, c] * f.loc[_sel, "p_play"]).groupby(f.loc[_sel, "posteam"]).transform("sum") for c in _cols} if _k == "car" and CAR_RB_ONLY else None
        for c in _cols: f.loc[_sel, c] = f.loc[_sel, c] * _mult
        if _old:        # the backs keep the same total as before; only the split among them changes
            for c in _cols:
                _new = (f.loc[_sel, c] * f.loc[_sel, "p_play"]).groupby(f.loc[_sel, "posteam"]).transform("sum")
                f.loc[_sel, c] = f.loc[_sel, c] * (_old[c] / _new.where(_new > 0)).fillna(1.0)
# Dec 3 (ADOPTED, Clinton's decision; replay 2024-26, TEST_LEDGER): fringe tight ends. Live Weeks 7-12 and the 2026 replay: TEs projected for 1-2 targets got about half of
# that (TE2/TE3 are on the field to block), while the team TE leader was about right. Within each team's TEs, receiving is
# multiplied by (targets / the team's top TE)^(K_TE-1); the team scaling below hands the freed volume back to everyone.
K_TE = float(__import__("os").environ.get("SHARE_K_TE", 1.3))   # 1.5 overshot (TEs 10% under in 2024-25); 1.3 adopted
if K_TE != 1.0:
    _te = nq & (f.pos == "TE")
    _b = f.loc[_te, "p_tgt"].clip(lower=0.05); _mult = (_b / _b.groupby(f.loc[_te, "posteam"]).transform("max")) ** (K_TE - 1)
    for c in REC_S: f.loc[_te, c] = f.loc[_te, c] * _mult
# ---- make each team add up: the pool gets POOL_FRAC of the team (the rest goes to players who aren't listed), counting
#      a Questionable player at his chance of playing. p_* stay "if he plays" numbers.
_q = f[f.pos == "QB"]     # a team with an uncertain starter has two quarterbacks: the team's passing line is their chance-weighted mix
qbt = _q[["p_att", "p_cmp", "p_pass_yds", "p_pass_1d"]].mul(_q.p_play, axis=0).groupby(_q.posteam).sum().div(_q.groupby("posteam").p_play.sum().clip(lower=0.5), axis=0)   # a Questionable starter with no listed backup: someone still throws the passes
recv = f[nq].assign(**{c: f.loc[nq, c] * f.loc[nq, "p_play"] for c in REC_S}).groupby("posteam")[REC_S].sum()
for stat, qcol in [("p_tgt", "p_att"), ("p_rec", "p_cmp"), ("p_rec_yds", "p_pass_yds"), ("p_rec_1d", "p_pass_1d")]:
    target = qbt[qcol] * (0.985 if stat == "p_tgt" else 1.0) * J.POOL_FRAC
    scale = (target / recv[stat]).reindex(f.posteam).to_numpy()
    f[stat] = np.where(f.pos != "QB", f[stat] * np.nan_to_num(scale, nan=1.0), f[stat])
# ---- recalibrate WR/TE receiving after the team scaling (tests/t_team_scale.py, Oct 17): proportional scaling to the QB's line
#      took the most from the top receivers (walk-forward bias +0.23 catches / +3.7 yds for the top 20%, and over-probabilities
#      ran ~12 pts low on DK lines). Fit on 2019-2026: actual = a + b x scaled. Removes the bias; MAE +0.7% (judgment call, see ledger).
RECAL = {"p_rec": (-0.028, 1.054), "p_tgt": (-0.069, 1.025), "p_rec_yds": (-0.651, 1.061)}
# Dec 3 (Clinton's decision, replay 2024-26, TEST_LEDGER): OFF. The Nov 3 P_ACTIVE share-out and the Nov 14 SHARE_K_REC concentration
# already move volume to the top pass catchers, so this boost counted that twice (live WR/TE catches ran 7-16% high). Off: catches
# MAE -1% and lean gone in 2025-26; known cost: receiving yards read ~4-6% low. RECAL_POS="WR,TE" restores the old behavior.
_wt = f.pos.isin([p for p in __import__("os").environ.get("RECAL_POS", "").split(",") if p])
for _c, (_a, _b) in RECAL.items():
    f.loc[_wt, _c] = (_a + _b * f.loc[_wt, _c]).clip(lower=0)
# QBs keep their own rushing projection; non-QBs share what's left of the team's carries
qb_car = (_q.p_car * _q.p_play).groupby(_q.posteam).sum()
team_car = f.drop_duplicates("posteam").set_index("posteam").v_car
other = (f.p_car * f.p_play)[nq].groupby(f.posteam[nq]).sum()
car_scale = ((team_car - qb_car.reindex(team_car.index).fillna(0)) * J.POOL_FRAC / other).reindex(f.posteam).to_numpy()
for stat in ["p_car", "p_rush_yds", "p_rush_1d"]:
    f[stat] = np.where(f.pos != "QB", f[stat] * np.nan_to_num(car_scale, nan=1.0), f[stat])
print("team scale ranges: receiving", np.nanmin(scale).round(2), "-", np.nanmax(scale).round(2),
      "| carries", np.nanmin(car_scale).round(2), "-", np.nanmax(car_scale).round(2))
_rs = pd.Series(scale, index=f.posteam).groupby(level=0).first()
_cs = pd.Series(car_scale, index=f.posteam).groupby(level=0).first()
REDIST = [dict(team=t, recv=round(float(_rs.get(t, 1)), 2), car=round(float(_cs.get(t, 1)), 2))
          for t in sorted(set(f.posteam)) if _rs.get(t, 1) >= 1.3 or _cs.get(t, 1) >= 1.5]

f = f.merge(td[["pid", "name", "lam_rush", "lam_rec", "exp_td", "rush_share", "p_td", "flag"]], on="pid", how="left")
f["p_rush_td"] = f.lam_rush.fillna(0)
f["p_rec_td"] = f.lam_rec.fillna(0)
f["p_pass_td"] = np.where(f.pos == "QB", f.exp_td * (1 - f.rush_share) * 0.97, 0)
f = f.merge(ints.rename(columns={"passer_player_id": "pid"}), on="pid", how="left")
f.loc[f.pos == "QB", "p_ints"] = f.loc[f.pos == "QB", "exp_ints"].fillna(f.loc[f.pos == "QB", "p_ints"])
for fmt, v in P.fantasy(f, "p_").items():
    f[f"p_fp_{fmt}"] = v

# ---- consistency, this season: quality starts / duds (PPR vs positional cutoffs) and per-game values for the
# priced stats, so the page can show "cleared this line in X of N games". Descriptive only: past QS rate showed no
# predictive power beyond average points (t < 1.6 at every position, 2022-25 split-half), so the model ignores it.
QS_AT = {"QB": 18.4, "RB": 11.1, "WR": 12.3, "TE": 10.1}
DUD_AT = {"QB": 10.5, "RB": 4.4, "WR": 6.0, "TE": 6.2}
_h = d[(~d._pred) & (d.season == SEASON)].copy()
_h["fp"] = P.fantasy(_h.assign(**{f"a_{c}": _h[c] for c in ["pass_yds","pass_td","ints","sacks","pass_1d","rush_yds","rush_td","rush_1d","rec","rec_yds","rec_td","rec_1d"]}), "a_")["ppr"]
_h = _h.sort_values("gameday")
CONS = {}
for pid, g_ in _h.groupby("pid"):
    pos_ = g_.pos.iloc[0]
    if pos_ not in QS_AT: continue
    CONS[pid] = dict(gp=int(len(g_)), qs=int((g_.fp >= QS_AT[pos_]).sum()), dud=int((g_.fp <= DUD_AT[pos_]).sum()),
                     hist={st: [round(float(x), 1) for x in g_[st]] for st in ["pass_yds", "rush_yds", "rec_yds", "rec"]})
# ---- steadiness rating (Oct 22, steady.py): role spread + output spread this season, ranked within position, plus
# flags for when the season no longer describes the role. A label and a filter only; never feeds a projection.
import steady as STD
try:
    _sh = STD.add_features(d[(~d._pred) & (d.season == SEASON)].copy(), include_current=True)
    STEADY = STD.ratings(_sh.groupby("pid").tail(1))
    _ov = json.load(open(f"news_overrides_wk{WEEK}.json"))
    _names = dict(zip(players.gsis_id, players.display_name))
    STEADY_FLAGS = STD.role_flags(_sh, f[["pid", "pos", "posteam"]].drop_duplicates("pid"), _ov, _names)
    print(f"steady: {len(STEADY)} rated, {len(STEADY_FLAGS)} role flags")
except Exception as e:   # never block the build over a label
    print("steady: skipped,", repr(e)); STEADY, STEADY_FLAGS = {}, {}
store = pickle.load(open("ratio_table.pkl", "rb"))
tab = store["tab"]
rows = []
for _, r in f.iterrows():
    if r.pos not in ("QB", "RB", "WR", "TE"):
        continue
    q = {}
    for st in P.RANGE_STATS:
        qs = P.quantiles_for(tab, st, r.pos, r[f"p_{st}"])
        if qs:
            q[st] = [round(x, 2) for x in qs]
    rows.append(dict(
        cons=CONS.get(r.pid),
        steady=dict(STEADY[r.pid], flags=STEADY_FLAGS.get(r.pid, [])) if r.pid in STEADY else (dict(flags=STEADY_FLAGS[r.pid]) if r.pid in STEADY_FLAGS else None),
        pid=r.pid, name=r["name"], pos=r.pos, team=r.posteam, opp=r.opp, implied=round(float(r.implied), 1),
        flag=r.flag if isinstance(r.flag, str) else "",
        mean={k: round(float(r[f"p_{k}"]), 2) for k in ["att", "cmp", "pass_yds", "pass_td", "ints", "sacks", "pass_1d",
                                                        "car", "rush_yds", "rush_td", "rush_1d",
                                                        "tgt", "rec", "rec_yds", "rec_td", "rec_1d",
                                                        "fp_legends", "fp_ppr", "fp_std"]},
        p_td=round(float(r.p_td), 3) if pd.notna(r.p_td) else None,
        snap=round(float(r.pr_snap), 3) if pd.notna(r.pr_snap) else None,
        last_snap=round(float(r.last_snap), 3) if pd.notna(r.last_snap) else None,
        wopr=round(float(1.5 * np.nan_to_num(r.pr_tgt_sh) + 0.7 * min(max(np.nan_to_num(r.pr_ay_sh), 0), 1)), 3), q=q))
# ---- game simulation: every player in a game simulated jointly (shared team volume, shared team TDs, role noise,
# hot/cold days, early exits). Shipped per player: simulated mean + quantiles for each stat and for fantasy points,
# which REPLACE the ratio-table ranges where the sim covers the stat, plus floor / ceiling / boom / bust.
import sim_model as S
rng = np.random.default_rng(2026 * 100 + WEEK)
N_SIM = 6000
BOOM_AT = {"QB": 25, "RB": 20, "WR": 20, "TE": 15}     # PPR points that count as a boom game
BUST_AT = {"QB": 12, "RB": 6, "WR": 6, "TE": 4}        # ... and a bust
STD_SCALE = {"QB": 1.0, "RB": 0.75, "WR": 0.7, "TE": 0.7}   # same thresholds scaled for standard scoring
sim_players = {}
for gid, g in f.groupby("game_id"):
    team_rows = {}
    for tm, x in g.groupby("posteam"):
        x = x.copy(); x["name"] = x["name"].fillna(x.pid)
        team_rows[tm] = x[["pid", "name", "pos", "p_tgt", "p_car", "p_rec", "p_rec_yds", "p_rush_yds", "e_catch", "e_ypt", "e_ypc",
                           "lam_rush", "lam_rec", "v_att", "v_car", "exp_td", "rush_share", "p_ints", "p_play", "p_pass_yds"]]
    sim = S.simulate_game(team_rows, n_sim=N_SIM, rng=rng, pool_frac=J.POOL_FRAC)
    for tm, ss in sim.items():
        for i, pid in enumerate(ss["pids"]):
            # a player who might sit: his own numbers are taken from the runs where he dresses ("if he plays");
            # teammates' numbers come from all runs, so they already carry the chance he sits
            act = ss.get("active"); keep = act[:, i] if (act is not None and not act[:, i].all() and act[:, i].any()) else slice(None)
            st = {k: ss[k][keep, i] for k in ["tgt", "rec", "rec_yds", "car", "rush_yds", "rec_td", "rush_td", "pass_yds", "pass_td", "cmp", "ints", "fp_ppr", "fp_std", "fp_dk"]}
            st["td"] = st["rec_td"] + st["rush_td"]
            sd = {k: [round(float(np.quantile(v, q)), 1) for q in P.QUANTS] for k, v in st.items()}
            sd["mean"] = {k: round(float(v.mean()), 2) for k, v in st.items()}
            sd["p_td"] = round(float((st["td"] >= 1).mean()), 3)
            pos = ss["pos"][i]
            for fmt in ("ppr", "std"):
                v = st[f"fp_{fmt}"]; k = 1.0 if fmt == "ppr" else STD_SCALE.get(pos, 1.0)
                sd[f"var_{fmt}"] = dict(floor=round(float(np.quantile(v, .1)), 1), ceil=round(float(np.quantile(v, .9)), 1),
                                       sd=round(float(v.std()), 1),
                                       boom=round(float((v >= BOOM_AT.get(pos, 20) * k).mean()), 3),
                                       bust=round(float((v <= BUST_AT.get(pos, 6) * k).mean()), 3))
            sd["dk"] = dict(pts=round(float(st["fp_dk"].mean()), 2), ceil=round(float(np.quantile(st["fp_dk"], .9)), 1))
            sim_players[pid] = sd
for r in rows:
    sp = sim_players.get(r["pid"])
    if sp is None:
        continue
    r["sim"] = sp
    for st in ["tgt", "rec", "rec_yds", "car", "rush_yds", "pass_yds", "pass_td", "cmp", "ints", "fp_ppr", "fp_std"]:
        r["q"][st] = sp[st]                       # simulated ranges replace the ratio-table ranges
    m0 = dict(r["mean"])
    for st in ["tgt", "rec", "rec_yds", "car", "rush_yds", "rec_td", "rush_td", "pass_yds", "pass_td", "cmp", "ints"]:
        if st in ("pass_yds", "pass_td", "cmp", "ints") and r["pos"] != "QB": continue
        r["mean"][st] = sp["mean"][st]
    for st, drv in [("rec_1d", "rec"), ("rush_1d", "car")]:      # first downs aren't simulated: move them with catches / carries
        if m0[drv] > 0.05: r["mean"][st] = round(m0[st] * sp["mean"][drv] / m0[drv], 2)
    r["p_play"] = round(float(_inj.p_play.get(r["pid"], 1.0)), 2)
    r["mean"]["fp_ppr"], r["mean"]["fp_std"] = sp["mean"]["fp_ppr"], sp["mean"]["fp_std"]   # points from the sim: TDs counted once, INTs included
    r["var"] = {fmt: sp[f"var_{fmt}"] for fmt in ("ppr", "std")}
    r["dk"] = sp["dk"]
# Nov 3 (replay 2024-25, TEST_LEDGER): the anytime-TD chance shown is a log-odds blend of the TD model's chance (weight 0.25) and
# the simulator's (0.75): Brier 0.1435 -> 0.1423 (2024), 0.1381 -> 0.1373 (2025, held out). The TD model alone was too flat
# (40%+ said 47%, scored 54%; under 10% said 7.4%, scored 5.7%). Written back to td_props so every table uses the same number;
# the TD model's own chance is kept as p_td_model so a rerun never blends twice.
W_SIM_TD = float(__import__("os").environ.get("W_SIM_TD", 0.75))
_lg = lambda p: np.log(p / (1 - p)); _il = lambda x: 1 / (1 + np.exp(-x))
_tdf = pd.read_csv(f"td_props_{SEASON}_wk{WEEK}.csv")
if "p_td_model" not in _tdf: _tdf["p_td_model"] = _tdf.p_td
_pm = _tdf.drop_duplicates("pid").set_index("pid").p_td_model
_bl = {}
for r in rows:
    sp = sim_players.get(r["pid"]); pm = _pm.get(r["pid"])
    if sp is None or pm is None or pd.isna(pm) or W_SIM_TD == 0: continue
    ps = min(max(sp["p_td"], 0.005), 0.995); pmc = min(max(float(pm), 0.005), 0.995)
    _bl[r["pid"]] = r["p_td"] = round(float(_il((1 - W_SIM_TD) * _lg(pmc) + W_SIM_TD * _lg(ps))), 3)
_tdf["p_td"] = [_bl.get(p, m) for p, m in zip(_tdf.pid, _tdf.p_td_model)]
if "fair_odds" in _tdf: _tdf["fair_odds"] = [round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p) for p in _tdf.p_td]
_tdf.to_csv(f"td_props_{SEASON}_wk{WEEK}.csv", index=False)
print("anytime-TD blend (sim weight %.2f): %d players, mean %.3f -> %.3f" % (W_SIM_TD, len(_bl), _tdf.p_td_model.mean(), _tdf.p_td.mean()))
out = dict(quants=P.QUANTS, recal=store["recal"], players=rows, redistrib=REDIST, boom_at=BOOM_AT, bust_at=BUST_AT, sim_params=dict(n_sim=N_SIM, share_sd=S.SHARE_SD, eff_sd=S.GAME_EFF_SD, exit_p=S.EXIT_P, td_overdisp=S.TD_OVERDISP))
json.dump(out, open(f"proj_{SEASON}_wk{WEEK}.json", "w"))
print("simulated", f.game_id.nunique(), "games x", N_SIM)

v = pd.DataFrame([dict(name=x["name"], pos=x["pos"], team=x["team"], opp=x["opp"], **x["mean"]) for x in rows])
pd.set_option("display.width", 220)
for grp, cols in [("QB", ["pass_yds", "pass_td", "ints", "rush_yds", "fp_legends", "fp_std"]),
                  ("RB", ["car", "rush_yds", "rec", "rec_yds", "fp_legends", "fp_ppr"]),
                  ("WR", ["tgt", "rec", "rec_yds", "fp_legends", "fp_ppr"]), ("TE", ["tgt", "rec", "rec_yds", "fp_legends"])]:
    print(f"\n{grp}"); print(v[v.pos == grp].sort_values("fp_legends", ascending=False).head(8)[["name", "team", "opp"] + cols].round(1).to_string(index=False))
print(f"\n{len(rows)} players; team check after scaling (QB pass yds vs sum of receivers), 3 teams:")
qbpy = v[v.pos == "QB"].groupby("team").pass_yds.mean()
recy = v[v.pos != "QB"].groupby("team").rec_yds.sum()
print(pd.DataFrame(dict(qb=qbpy, receivers=recy)).dropna().head(3).round(0))
