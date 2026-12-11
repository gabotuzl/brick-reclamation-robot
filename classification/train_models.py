# ============================================================================
# Brick damage classification (tasks 2.4 + 2.5): train and evaluate the two models, in one file.
# Run in Google Colab on a GPU runtime (T4): paste this whole file into one cell and run it (~20 min).
#
# Needs in Drive "MIE1075 Project/classification/":
#   split.json   brick_index.json (copy of assets/bricks/index.json)   classify.py (only for step 4, the package check)
#   wrist.zip, spin.zip (made by generate_data.py): in the DATA subfolder (v2/), where all outputs also go
#   models/wrist_best.pt + crops.json (only with REUSE_WRIST)
#
# Steps (choose which to run in STEPS below):
#   1. load      unzip the data to Colab's local disk, drop unusable wrist photos, pick the crops, cache them
#   2. train     train the wrist model, then the spin model (ResNet-18, ImageNet-pretrained). Saves
#                models/wrist_best.pt, models/spin_best.pt and a score for every photo (preds_wrist.csv, preds_spin.csv)
#   3. evaluate  thresholds chosen on the VALIDATION bricks, then the whole system on the TEST bricks
#                (saves results_per_image.csv, results_system.csv, results_views.csv)
#   4. check     checks classify.py (the robot package) against steps 2-3: exact thresholds, same results,
#                same scores on real test photos
# Step 1 must run in the same Colab session as step 2 (Colab's local disk is wiped on disconnect).
# Steps 3 and 4 only need Drive, so they can run on their own (STEPS = ["evaluate", "check"]).
# split.json (which library bricks are train / val / test) was made once, by library brick, 70/15/15,
# stratified by defect type, seed 1075; don't remake it.
# ============================================================================
STEPS = ["load", "train", "evaluate", "check"]
DATA = "v3"         # which data: "v3" = Drive "classification/v3/" (+ swinging grasps, Nov 28); "v2" = realistic
                    # grasp depth (Nov 27); "" = the original data
REUSE_WRIST = True  # True: don't retrain the wrist model, reuse classification/models/wrist_best.pt (its photo is
                    # taken before the grasp, so v2 didn't change it) and just score the new wrist photos with it
FR_WRIST = 0.01   # wrist threshold: at most 1% of good bricks rejected by the wrist check (val)
FR_SPIN = 0.04    # spin threshold: at most 4% of good bricks rejected by the spin (val)
                  # -> together about 5% of good bricks wrongly rejected
BATCH, LR = 64, 3e-4
EPOCHS = {"wrist": 8, "spin": 12}   # the spin model was still improving at epoch 8


# ---------------------------------------------------------------- 1. load the data (~7 min)
def load_data():
    import os, re, json, glob, zipfile, time
    import numpy as np
    import pandas as pd
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor

    BASE = "/content/drive/MyDrive/MIE1075 Project"
    ROOT = f"{BASE}/classification"
    CLS = f"{ROOT}/{DATA}" if DATA else ROOT
    LOCAL = f"/content/cls_data_{DATA}" if DATA else "/content/cls_data"
    if not os.path.exists(BASE):
        from google.colab import drive
        drive.mount("/content/drive")
    os.makedirs(LOCAL, exist_ok=True)
    t0 = time.time()

    # --- 1. Unzip onto local disk (reading thousands of files from Drive is slow) ---
    for cam in ("wrist", "spin"):
        if not os.path.exists(f"{LOCAL}/{cam}"):
            print(f"unzipping {cam}.zip ...", flush=True)
            with zipfile.ZipFile(f"{CLS}/{cam}.zip") as z:
                z.extractall(LOCAL)
    print(f"data on local disk ({time.time() - t0:.0f} s)")

    split = json.load(open(f"{ROOT}/split.json"))
    defect_of = {b["name"]: (b["defect"] or "good") for b in json.load(open(f"{ROOT}/brick_index.json"))}

    # --- 2. Read every label. File names: {kind}{pile}_brick{i}[_view{v}], kind = train, val or test ---
    NAME = re.compile(r"([a-z]+)(\d+)_brick(\d+)(?:_view(\d+))?$")

    def read(args):
        cam, path = args
        f = np.load(path)
        m = f["mask"]
        ys, xs = np.nonzero(m)
        kind, ep, brick, view = NAME.match(os.path.basename(path)[:-4]).groups()
        mesh = str(f["mesh"]).replace("_full", "")
        has = len(xs) > 0
        return {"dataset": cam, "camera": cam, "image": path.replace("/labels/", "/images/")[:-4] + ".png",
                "kind": kind, "pile": f"{kind}{ep}", "episode": int(ep), "brick": int(brick),
                "view": int(view) if view is not None else -1,
                "mesh": mesh, "defect": defect_of[mesh], "split": split[mesh],
                "damaged": bool(f["damaged"]), "defect_pixels": int(f["defect_pixels"]),
                "visible": bool(f["defect_visible"]), "mask_pixels": int(m.sum()),
                "cx": float(xs.mean()) if has else np.nan, "cy": float(ys.mean()) if has else np.nan,
                "x0": int(xs.min()) if has else -1, "x1": int(xs.max()) if has else -1,
                "y0": int(ys.min()) if has else -1, "y1": int(ys.max()) if has else -1}

    jobs = [(cam, p) for cam in ("wrist", "spin") for p in sorted(glob.glob(f"{LOCAL}/{cam}/labels/*.npz"))]
    with ThreadPoolExecutor(8) as pool:
        df = pd.DataFrame(list(pool.map(read, jobs)))
    print(f"read {len(df)} labels ({time.time() - t0:.0f} s)")
    assert ((df.kind == "test") == (df.split == "test")).all(), "test piles must contain exactly the test bricks"
    assert (df[df.kind == "val"].split == "val").all(), "val piles must contain only val bricks"

    # --- 3. Which images are usable ---
    # Wrist: drop photos where the target brick is mostly hidden (< 5,000 visible pixels; a typical photo
    # shows ~40,000): buried behind other bricks, or the arm couldn't reach the brick so it's barely in frame.
    # Partly covered bricks are kept: the labels are still correct and that's what the robot will see.
    # Spin: only drop empty masks.
    df["usable"] = (df.mask_pixels > 0) & ((df.camera == "spin") | (df.mask_pixels >= 5000))

    # --- 4. One fixed crop per camera, covering 98% of the (usable) training bricks ---
    crops = {}
    for cam in ("wrist", "spin"):
        d = df[(df.camera == cam) & df.usable & (df.split != "test")]
        x0, x1 = d.x0.quantile(0.01) - 8, d.x1.quantile(0.99) + 8
        y0, y1 = d.y0.quantile(0.01) - 8, d.y1.quantile(0.99) + 8
        w, h = int(np.ceil((x1 - x0) / 32) * 32), int(np.ceil((y1 - y0) / 32) * 32)   # multiples of 32
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left = int(np.clip(round(cx - w / 2), 0, 640 - w)); top = int(np.clip(round(cy - h / 2), 0, 480 - h))
        crops[cam] = [left, top, w, h]
    if REUSE_WRIST and DATA:
        crops["wrist"] = json.load(open(f"{ROOT}/crops.json"))["wrist"]    # the reused model's own crop
    json.dump(crops, open(f"{CLS}/crops.json", "w"))
    print("crops (left, top, width, height):", crops)

    # --- 5. Cache all crops as one array per camera on local disk ---
    df["row"] = df.groupby("dataset").cumcount()             # position in that camera's .npy
    for cam in ("wrist", "spin"):
        d = df[df.dataset == cam]
        left, top, w, h = crops[cam]
        arr = np.lib.format.open_memmap(f"{LOCAL}/{cam}.npy", mode="w+", dtype=np.uint8, shape=(len(d), h, w, 3))
        def load(i_path):
            i, path = i_path
            arr[i] = np.asarray(Image.open(path).convert("RGB"))[top:top + h, left:left + w]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(load, enumerate(d.image)))
        arr.flush()
        print(f"cached {cam} ({time.time() - t0:.0f} s)", flush=True)
    df.to_csv(f"{CLS}/index_v3.csv", index=False)
    df.to_csv(f"{LOCAL}/index_v3.csv", index=False)

    # --- Summary ---
    u = df[df.usable]
    print("\nusable images per camera / split:")
    print(u.groupby(["camera", "split"]).size().unstack(fill_value=0).to_string())
    print("\npositive share (damage visible):")
    print(u.groupby(["camera", "split"]).visible.mean().unstack().round(3).to_string())
    print("\nbricks per camera / split:", u.groupby(["camera", "split"]).apply(lambda g: g.groupby(["pile", "brick"]).ngroups).unstack().to_dict())
    print("distinct library bricks:", u.groupby("camera").mesh.nunique().to_dict())
    print("wrist photos dropped (brick mostly hidden):", int((~df.usable & (df.camera == "wrist")).sum()))
    print("wrist photos by defect type:", u[u.camera == "wrist"].defect.value_counts().to_dict())


# ---------------------------------------------------------------- 2. train one model (wrist ~2 min, spin ~5 min)
def train(CAMERA):
    EPOCHS_ = EPOCHS[CAMERA]

    import os, json, time
    import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
    from sklearn.metrics import roc_auc_score, average_precision_score

    ROOT = "/content/drive/MyDrive/MIE1075 Project/classification"
    CLS = f"{ROOT}/{DATA}" if DATA else ROOT
    LOCAL = f"/content/cls_data_{DATA}" if DATA else "/content/cls_data"
    os.makedirs(f"{CLS}/models", exist_ok=True)
    reuse = CAMERA == "wrist" and REUSE_WRIST and DATA
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0); rng = np.random.default_rng(0)

    df = pd.read_csv(f"{LOCAL}/index_v3.csv")
    arrays = {CAMERA: np.load(f"{LOCAL}/{CAMERA}.npy", mmap_mode="r")}
    d = df[(df.dataset == CAMERA) & df.usable].reset_index(drop=True)      # train/val bricks come from train piles
    tr, va = d[d.split == "train"], d[d.split == "val"]
    print(f"{CAMERA}: train {len(tr)} images ({tr.visible.mean():.1%} positive), val {len(va)} images, device {dev}")

    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255

    def load(dataset, rows):
        """Crops from one dataset's cache, in the given order (B, H, W, 3) uint8."""
        return np.asarray(arrays[dataset][np.sort(rows)])[np.argsort(np.argsort(rows))]

    def batch(datasets, rows, augment):
        """datasets: one name, or one name per row (rows can come from several datasets)."""
        datasets = np.broadcast_to(np.asarray(datasets), np.shape(rows))
        x = np.empty((len(rows),) + arrays[datasets[0]].shape[1:], np.uint8)
        for ds in np.unique(datasets):
            sel = datasets == ds
            x[sel] = load(ds, np.asarray(rows)[sel])
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float()
        if augment:
            B, _, H, W = x.shape
            # small shift (the arm / grasp is never exactly in the same place), +-8 px
            pad = nn.functional.pad(x, (8, 8, 8, 8), mode="replicate")
            dx, dy = rng.integers(0, 17, 2)
            x = pad[:, :, dy:dy + H, dx:dx + W]
            # brightness / contrast per image, random left-right flip
            b = 1 + 0.2 * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)
            c = 1 + 0.2 * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - m) * c + m) * b
            flip = torch.rand(B, device=dev) < 0.5
            x[flip] = x[flip].flip(-1)
            x = x.clamp(0, 255)
        return (x - MEAN) / STD

    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(dev)
    pos = tr.visible.mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=dev))   # balance the rare positives
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS_ * int(np.ceil(len(tr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    @torch.no_grad()
    def predict(datasets, rows):
        model.eval()
        datasets = np.broadcast_to(np.asarray(datasets), np.shape(rows))
        out = []
        for i in range(0, len(rows), 128):
            with torch.autocast(dev, enabled=dev == "cuda"):
                out.append(torch.sigmoid(model(batch(datasets[i:i + 128], rows[i:i + 128], False)).float().squeeze(1)).cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    best, hist, t0 = -1, [], time.time()
    y_tr, r_tr, d_tr = tr.visible.values.astype(np.float32), tr.row.values, tr.dataset.values
    if reuse:                                                   # no training: copy the old model, score with it
        import shutil
        shutil.copy(f"{ROOT}/models/wrist_best.pt", f"{CLS}/models/wrist_best.pt")
        model.load_state_dict(torch.load(f"{CLS}/models/wrist_best.pt", map_location=dev))
        p = predict(va.dataset.values, va.row.values)
        best = average_precision_score(va.visible, p)
        print(f"reusing the original wrist model: val AUC {roc_auc_score(va.visible, p):.3f}, val AP {best:.3f} on the new photos")
        EPOCHS_ = 0
    for ep in range(EPOCHS_):
        model.train()
        perm, losses = rng.permutation(len(tr)), []
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            x, y = batch(d_tr[idx], r_tr[idx], True), torch.from_numpy(y_tr[idx]).to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x).squeeze(1).float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        p = predict(va.dataset.values, va.row.values)
        auc, ap = roc_auc_score(va.visible, p), average_precision_score(va.visible, p)
        hist.append({"epoch": ep + 1, "train_loss": np.mean(losses), "val_auc": auc, "val_ap": ap})
        tag = ""
        if ap > best:
            best, tag = ap, "  <- best so far, saved"
            torch.save(model.state_dict(), f"{CLS}/models/{CAMERA}_best.pt")
        print(f"epoch {ep + 1}: loss {np.mean(losses):.3f}, val AUC {auc:.3f}, val AP {ap:.3f} ({time.time() - t0:.0f} s){tag}", flush=True)
    if hist:
        pd.DataFrame(hist).to_csv(f"{CLS}/models/{CAMERA}_history.csv", index=False)

    # Score every usable image of this camera (train/val/test) with the best model
    model.load_state_dict(torch.load(f"{CLS}/models/{CAMERA}_best.pt", map_location=dev))
    d = d.assign(score=predict(CAMERA, d.row.values))
    d.to_csv(f"{CLS}/preds_{CAMERA}.csv", index=False)
    print(f"saved models/{CAMERA}_best.pt and preds_{CAMERA}.csv (best val AP {best:.3f})")


# ---------------------------------------------------------------- 3. evaluate (~1 min)
def evaluate():
    import numpy as np, pandas as pd
    from sklearn.metrics import roc_auc_score, average_precision_score

    ROOT = "/content/drive/MyDrive/MIE1075 Project/classification"
    CLS = f"{ROOT}/{DATA}" if DATA else ROOT
    pw, ps = pd.read_csv(f"{CLS}/preds_wrist.csv"), pd.read_csv(f"{CLS}/preds_spin.csv")
    pct = lambda x: f"{100 * np.mean(x):.1f}%"

    def wilson(k, n, z=1.96):
        """95% confidence interval for a proportion k/n."""
        if n == 0:
            return "n/a"
        p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return f"{max(0, 100 * (c - h)):.0f}-{min(100, 100 * (c + h)):.0f}%"

    VIEW_SETS = {12: list(range(12)), 6: list(range(0, 12, 2)), 4: list(range(0, 12, 3)), 3: list(range(0, 12, 4))}

    def spin_bricks(d, views, agg):
        """One row per spun brick: spin score combined over the chosen views (max, or mean of the top 2)."""
        d = d[d.view.isin(views)]
        g = d.groupby(["pile", "brick"])
        out = g.agg(mesh=("mesh", "first"), defect=("defect", "first"), damaged=("damaged", "first"),
                    seen=("visible", "any")).reset_index()
        out["score"] = g.score.apply(lambda s: s.max() if agg == "max" else np.sort(s.values)[-2:].mean()).values
        return out

    vw, vs = pw[pw.split == "val"], ps[ps.split == "val"]
    t_w = np.quantile(vw[~vw.damaged].score, 1 - FR_WRIST)

    def spin_threshold(views, fr):
        """Combining rule and threshold for these views, chosen on the val bricks: the good-brick reject rate is at most
        `fr`, and of the two combining rules the one that catches more val bricks whose damage shows is kept."""
        cands = []
        for agg in ("max", "top2"):
            b = spin_bricks(vs, views, agg)
            thr = np.quantile(b[~b.damaged].score, 1 - fr)
            cands.append((np.mean(b[b.seen].score >= thr), agg, thr))
        return max(cands)

    jw = pw[pw.split == "test"][["pile", "brick", "score", "visible"]].rename(columns={"score": "wrist", "visible": "wrist_seen"})
    js = ps[ps.split == "test"]

    def system(views, fr):
        """Per test brick: wrist decision, spin decision, and the system decision (wrist reject, else spin)."""
        _, agg, t_s = spin_threshold(views, fr)
        b = spin_bricks(js, views, agg).merge(jw, on=["pile", "brick"])   # bricks without a usable wrist photo drop out
        b["w"], b["s"] = b.wrist >= t_w, b.score >= t_s
        b["reject"] = b.w | b.s
        return b, agg, t_s

    # ---------------- A. Per image, test bricks ----------------
    print("=== A. Per image, test bricks (label: damage visible in the image) ===")
    rows = []
    for cam, p in (("wrist", pw), ("spin", ps)):
        t, v = p[p.split == "test"], p[p.split == "val"]
        thr = np.quantile(v[~v.visible].score, 0.95)        # per-image operating point: 5% false alarms on val
        rows.append({"camera": cam, "test images": len(t), "positives": int(t.visible.sum()),
                     "ROC-AUC": round(roc_auc_score(t.visible, t.score), 3),
                     "avg precision": round(average_precision_score(t.visible, t.score), 3),
                     "recall @5% false alarms": pct(t[t.visible].score >= thr),
                     "false alarms": pct(t[~t.visible].score >= thr)})
        print(f"\n{cam}: recall by defect type and by damage size (same threshold):")
        tv = t[t.visible].copy()
        tv["size"] = pd.cut(tv.defect_pixels, [20, 50, 100, 200, 500, 10**9], right=False,
                            labels=["20-49", "50-99", "100-199", "200-499", "500+"])
        tv["hit"] = tv.score >= thr
        print("  by type:", {k: f"{pct(g.hit)} (n={len(g)})" for k, g in tv.groupby("defect")})
        print("  by size (px):", {str(k): f"{pct(g.hit)} (n={len(g)})" for k, g in tv.groupby("size", observed=True)})
    resA = pd.DataFrame(rows)
    print("\n" + resA.to_string(index=False))

    # ---------------- B. Thresholds on validation bricks ----------------
    n_val_good = int((~spin_bricks(vs, VIEW_SETS[12], "max").damaged).sum())
    print(f"\n=== B. Thresholds (validation bricks only: {vs.groupby(['pile', 'brick']).ngroups} spun val bricks, "
          f"{n_val_good} of them good) ===")
    print(f"wrist: threshold {t_w:.3f} (rejects {FR_WRIST:.0%} of good bricks on val)")
    _, agg12, t_s12 = spin_threshold(VIEW_SETS[12], FR_SPIN)
    import json
    json.dump({"WRIST_THRESHOLD": float(t_w), "SPIN_THRESHOLD": float(t_s12), "spin_combine_12_views": agg12},
              open(f"{CLS}/thresholds.json", "w"), indent=1)
    for n, views in VIEW_SETS.items():
        catch, agg, thr = spin_threshold(views, FR_SPIN)
        print(f"spin, {n:2d} views: combine with '{agg}', threshold {thr:.3f} -> val catches {catch:.1%} of bricks whose damage shows")

    # ---------------- C. Whole system on the test piles ----------------
    print("\n=== C. Whole system, test piles (every test brick through both stages), 12 spin views ===")
    b, _, _ = system(VIEW_SETS[12], FR_SPIN)
    n_all = js.groupby(["pile", "brick"]).ngroups
    dmg, good = b[b.damaged], b[~b.damaged]
    results = []
    for name, rej in (("wrist only", b.w), ("spin only", b.s), ("wrist + spin", b.reject)):
        k = int(rej[b.damaged].sum())
        results.append({"system": name, "damaged caught": f"{pct(rej[b.damaged])} ({k}/{len(dmg)})", "95% CI": wilson(k, len(dmg)),
                        "good wrongly rejected": f"{pct(rej[~b.damaged])} ({int(rej[~b.damaged].sum())}/{len(good)})"})
    ceil = b.wrist_seen | b.seen                               # damage visible to either camera at all
    kc = int(ceil[b.damaged].sum())
    results.append({"system": "ceiling: perfect classifier", "damaged caught": f"{pct(ceil[b.damaged])} ({kc}/{len(dmg)})",
                    "95% CI": wilson(kc, len(dmg)), "good wrongly rejected": "0.0%"})
    resC = pd.DataFrame(results)
    right = int((b.reject == b.damaged).sum())
    print(f"{len(b)} of {n_all} test bricks have a usable wrist photo (the rest: brick mostly hidden in the wrist photo)")
    print(resC.to_string(index=False))
    print(f"overall: {right}/{len(b)} bricks sorted correctly ({100 * right / len(b):.1f}%); "
          f"spin skipped (wrist reject) for {pct(b.w)} of bricks")
    print("\nwrist + spin, damaged bricks by defect type:")
    print(pd.DataFrame([{"defect": t, "bricks": len(g), "caught": pct(g.reject), "wrist caught": pct(g.w), "spin caught": pct(g.s)}
                        for t, g in dmg.groupby("defect")]).to_string(index=False))

    # ---------------- D. How many spin views are needed ----------------
    print("\n=== D. Number of spin views (wrist + spin; thresholds tuned on val for each view count and budget) ===")
    rows, by_setting = [], {}
    for fr in (0.01, 0.02, 0.04):
        for n, views in VIEW_SETS.items():
            bb, agg, _ = system(views, fr)
            by_setting[(fr, n)] = bb
            d, g = bb[bb.damaged], bb[~bb.damaged]
            k = int(d.reject.sum())
            rows.append({"spin budget (val)": f"{fr:.0%}", "views": n, "combine": agg,
                         "damaged caught": f"{pct(d.reject)} ({k}/{len(d)})", "95% CI": wilson(k, len(d)),
                         "good wrongly rejected": f"{pct(g.reject)} ({int(g.reject.sum())}/{len(g)})",
                         "spin photos per brick": n})
    resD = pd.DataFrame(rows)
    print(resD.to_string(index=False))
    print("\nSame bricks, 4 views vs 12 views (paired: how many bricks the two settings decide differently):")
    for fr in (0.01, 0.02, 0.04):
        a, c = by_setting[(fr, 4)].set_index(["pile", "brick"]), by_setting[(fr, 12)].set_index(["pile", "brick"])
        a = a.loc[c.index]
        dm, gd = c.damaged, ~c.damaged
        print(f"  budget {fr:.0%}: damaged caught by 12 only: {int((c.reject & ~a.reject & dm).sum())}, by 4 only: "
              f"{int((a.reject & ~c.reject & dm).sum())} | good rejected by 12 only: {int((c.reject & ~a.reject & gd).sum())}, "
              f"by 4 only: {int((a.reject & ~c.reject & gd).sum())}")
    resA.to_csv(f"{CLS}/results_per_image.csv", index=False)
    resC.to_csv(f"{CLS}/results_system.csv", index=False)
    resD.to_csv(f"{CLS}/results_views.csv", index=False)
    print("\nsaved results_per_image.csv, results_system.csv, results_views.csv and thresholds.json")


# ---------------------------------------------------------------- 4. check the robot package classify.py (~2 min)
def check_package():
    import os, sys, zipfile, io, time
    import numpy as np, pandas as pd
    from PIL import Image

    BASE = "/content/drive/MyDrive/MIE1075 Project"
    ROOT = f"{BASE}/classification"
    CLS = f"{ROOT}/{DATA}" if DATA else ROOT
    if not os.path.exists(BASE):
        from google.colab import drive
        drive.mount("/content/drive")
    sys.path.insert(0, ROOT)
    import importlib, classify as C
    importlib.reload(C)
    t0 = time.time()

    pw, ps = pd.read_csv(f"{CLS}/preds_wrist.csv"), pd.read_csv(f"{CLS}/preds_spin.csv")

    def spin_bricks(d):
        """One row per spun brick, score = mean of the top 2 views (12 views), like step 3 (evaluate)."""
        g = d.groupby(["pile", "brick"])
        out = g.agg(damaged=("damaged", "first"), n=("score", "size")).reset_index()
        out["score"] = g.score.apply(lambda s: np.sort(s.values)[-C.TOP_K:].mean()).values
        return out

    # ---------------- 1. Thresholds ----------------
    vw, vs = pw[pw.split == "val"], spin_bricks(ps[ps.split == "val"])
    t_w = np.quantile(vw[~vw.damaged].score, 1 - 0.01)
    t_s = np.quantile(vs[~vs.damaged].score, 1 - 0.04)
    print("=== 1. Thresholds ===")
    print(f"wrist: exact {t_w:.6f}, in classify.py {C.WRIST_THRESHOLD}")
    print(f"spin:  exact {t_s:.6f}, in classify.py {C.SPIN_THRESHOLD}")

    # ---------------- 2. Decision rule on all test bricks ----------------
    jw = pw[pw.split == "test"][["pile", "brick", "score"]].rename(columns={"score": "wrist"})
    b = spin_bricks(ps[ps.split == "test"]).merge(jw, on=["pile", "brick"])
    def run(tw, ts):
        dec = [C.decide({"damaged": w >= tw}, {"damaged": s >= ts}) for w, s in zip(b.wrist, b.score)]
        return np.array(dec) == "reject"
    rej_frozen, rej_exact = run(C.WRIST_THRESHOLD, C.SPIN_THRESHOLD), run(t_w, t_s)
    d = b.damaged.values
    print("\n=== 2. Package decision rule, test bricks ===")
    print(f"{len(b)} test bricks: damaged caught {rej_frozen[d].sum()}/{d.sum()} ({100 * rej_frozen[d].mean():.1f}%), "
          f"good rejected {rej_frozen[~d].sum()}/{(~d).sum()} ({100 * rej_frozen[~d].mean():.1f}%)")
    print(f"test bricks whose decision changes with the rounded thresholds: {(rej_frozen != rej_exact).sum()}")

    # ---------------- 3. Package on real photos ----------------
    print("\n=== 3. Package on real test photos ===")
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    models = C.load_classifiers(f"{CLS}/models/wrist_best.pt", f"{CLS}/models/spin_best.pt", device=dev)
    rng = np.random.default_rng(0)

    def reader(cam):
        z = zipfile.ZipFile(f"{CLS}/{cam}.zip")
        members = {os.path.basename(n): n for n in z.namelist() if "/images/" in n}
        return lambda path: np.asarray(Image.open(io.BytesIO(z.read(members[os.path.basename(path)]))).convert("RGB"))

    # wrist: 150 random test photos
    read = reader("wrist")
    t = pw[pw.split == "test"].sample(150, random_state=0)
    got = np.array([C.classify_wrist(models, read(p))["score"] for p in t.image])
    diff = np.abs(got - t.score.values)
    flips = ((got >= C.WRIST_THRESHOLD) != (t.score.values >= C.WRIST_THRESHOLD)).sum()
    print(f"wrist, 150 photos: max score difference {diff.max():.4f} (mean {diff.mean():.5f}), decisions changed {flips}")

    # spin: 25 random test bricks with all 12 views
    read = reader("spin")
    tb = spin_bricks(ps[ps.split == "test"])
    tb = tb[tb.n == C.N_VIEWS].sample(25, random_state=0)
    rows = ps[ps.split == "test"].set_index(["pile", "brick"])
    got, ref = [], []
    for pile, brick, s in zip(tb.pile, tb.brick, tb.score):
        imgs = [read(p) for p in rows.loc[(pile, brick)].sort_values("view").image]
        got.append(C.classify_spin(models, imgs)["score"]); ref.append(s)
    got, ref = np.array(got), np.array(ref)
    diff = np.abs(got - ref)
    flips = ((got >= C.SPIN_THRESHOLD) != (ref >= C.SPIN_THRESHOLD)).sum()
    print(f"spin, 25 bricks x 12 views: max score difference {diff.max():.4f} (mean {diff.mean():.5f}), decisions changed {flips}")
    print(f"\n({time.time() - t0:.0f} s; small differences ~0.001 are expected: step 2 scored on GPU in half precision)")


if "load" in STEPS:
    print("\n################ 1. LOAD ################"); load_data()
if "train" in STEPS:
    for cam in ("wrist", "spin"):
        print(f"\n################ 2. TRAIN {cam.upper()} ################"); train(cam)
if "evaluate" in STEPS:
    print("\n################ 3. EVALUATE ################"); evaluate()
if "check" in STEPS:
    print("\n################ 4. CHECK classify.py ################"); check_package()
