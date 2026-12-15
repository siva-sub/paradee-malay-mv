#!/usr/bin/env python3
"""Build a single multi-voice Malay ONNX from Suarify's Kucing (8 voices) and Kecil (6) single-voice models.

Canonical graph = Suarify/kecil-tts-yati-v0.5.0 (newest Paradee-8M-v1.3 export).
Every Kucing/Kecil voice's weights are mapped onto the canonical graph (by name for
named tensors, by structural role for the exporter's unnamed MatMul/LSTM weights),
and voice-dependent tensors become voice-indexed tables selected by a new `voice` input.
The graph is extended with the per-voice post-processing the originals baked in
(F0 multiplier, output gain), plus explicit `f0_scale` and `energy` inputs.
"""
from __future__ import annotations
import json, collections, copy, os, sys
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get("MALAY_SOURCES", ROOT / "sources"))
CANON = BASE / "kecil_y5" / "model_quantized.onnx"
OUT_DEFAULT = ROOT / "model" / "paradee_malay_mv.onnx"
META_DEFAULT = ROOT / "model" / "voices_build.json"

VOICES = [
    # name, folder, source repo, license
    ("elena",   "kucing_elena",  "Suarify/kucing-tts-elena-0.2",  "Apache-2.0"),
    ("omar",    "kucing_omar",   "Suarify/kucing-tts-omar-0.2",   "Apache-2.0"),
    ("gary",    "kucing_gary",   "Suarify/kucing-tts-gary-0.2",   "Apache-2.0"),
    ("eda",     "kucing_eda",    "Suarify/kucing-tts-eda-0.2",    "Apache-2.0"),
    ("gita",    "kucing_gita",   "Suarify/kucing-tts-gita-0.2",   "Apache-2.0"),
    ("danial",  "kucing_danial", "Suarify/kucing-tts-danial-0.2", "Apache-2.0"),
    ("arif",    "kucing_arif",   "Suarify/kucing-tts-arif-0.2",   "Apache-2.0"),
    ("seri",    "kucing_seri",   "Suarify/kucing-tts-seri-0.2",   "Apache-2.0"),
    ("michael", "kecil_m",       "Suarify/kecil-tts-michael-v0.3.1", "CC-BY-4.0"),
    ("yati",    "kecil_y",       "Suarify/kecil-tts-yati-v0.4.1", "CC-BY-4.0"),
    ("yati_v05","kecil_y5",      "Suarify/kecil-tts-yati-v0.5.0", "CC-BY-4.0"),
    ("nicole",  "kecil_n",       "Suarify/kecil-tts-nicole-v0.2", "CC-BY-4.0"),
    ("firdaus", "kecil_f",       "Suarify/kecil-tts-firdaus-v0.1","CC-BY-4.0"),
    ("sean",    "kecil_s",       "Suarify/kecil-tts-sean-v0.1",   "CC-BY-4.0"),
]

def load(path):
    m = onnx.load(str(path)); g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i, x in enumerate(n.input):
            cons[x].append((n, i))
    return m, g, inits, cons

def suffix(nm):
    for s in ("_q", "_s16", "_z", "_16"):
        if nm.endswith(s):
            return s
    return ""

def role_key(g, cons, name):
    """Structural role of an initializer: named-node consumption points reached
    through the exporter's unnamed Cast/Dequantize/MatMul/LSTM plumbing.
    Identity nodes are export artefacts and are skipped (but traversed)."""
    q = collections.deque([name]); seen = set(); reach = set()
    while q:
        x = q.popleft()
        for n, i in cons.get(x, []):
            nm = n.name or ""
            if nm and not nm.startswith("Identity"):
                reach.add((nm, n.op_type, i))
                continue
            # unnamed (Cast/Dequantize/MatMul/...) or Identity: keep walking
            for o in n.output:
                if o not in seen:
                    seen.add(o); q.append(o)
    return tuple(sorted(reach))

def cval(g, inits, x):
    """Value of a scalar constant tensor (initializer or Constant node)."""
    if x in inits:
        return np.asarray(inits[x]).reshape(-1).copy()
    for n in g.node:
        if x in n.output and n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t).reshape(-1).copy()
    return None

def extract_meta(g, inits, cons):
    """Per-voice graph-level parameters: output gain, F0 multiplier/threshold, arch."""
    # output gain: walk back from 'waveform' through Mul(const)
    out_name = [o.name for o in g.output][0]
    prod = [n for n in g.node if out_name in n.output][0]
    gain = 1.0
    node = prod
    while node.op_type == "Mul":
        c = None
        for x in node.input:
            v = cval(g, inits, x)
            if v is not None and v.size == 1:
                c = float(v[0])
        if c is None:
            break
        gain *= c
        # continue back through the other input
        continue_from = [x for x in node.input if cval(g, inits, x) is None]
        if len(continue_from) != 1:
            break
        nxt = [n for n in g.node if continue_from[0] in n.output]
        if not nxt:
            break
        node = nxt[0]
    # F0 path: Find Mul with input named /Squeeze_output_0 (raw F0 after Squeeze)
    raw_names = [t for t in inits if t == "ts.style"]  # unused placeholder
    raw_tensor = None
    for n in g.node:
        if n.op_type == "Squeeze" and n.input and "F0_proj" in n.input[0]:
            raw_tensor = n.output[0]
            break
    if raw_tensor is None:
        # fallback: /Squeeze_output_0
        raw_tensor = "/Squeeze_output_0"
    f0mul = 1.0; thr = 50.0; has_where = False
    for n in g.node:
        if n.op_type == "Mul" and raw_tensor in n.input:
            for x in n.input:
                v = cval(g, inits, x)
                if v is not None and v.size == 1 and x != raw_tensor:
                    f0mul = float(v[0])
        if n.op_type == "Where" and raw_tensor in n.input:
            has_where = True
        if n.op_type == "Greater" and raw_tensor in n.input:
            for x in n.input:
                v = cval(g, inits, x)
                if v is not None and v.size == 1:
                    thr = float(v[0])
    is_new = any(t.startswith("ts.lf0_") for t in inits)
    K = int(inits["head.k_16"].shape[1]) if "head.k_16" in inits else 64
    return dict(gain=gain, f0mul=f0mul, threshold=thr, has_where=has_where, is_new=is_new, K=K, legacy_head=False)

def build(canon_path=CANON, out_path=OUT_DEFAULT, meta_out=META_DEFAULT):
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    cm, cg, ci, cc = load(canon_path)
    N = len(VOICES)
    names = [v[0] for v in VOICES]
    g = cg
    crole = {k: role_key(cg, cc, k) for k in ci}
    # ---------------- 1. map every canonical slot for every voice ----------------
    meta = {}; rows_by_voice = {}; old_names = {}
    for name, folder, repo, lic in VOICES:
        sm, sg, si, sc = load(BASE / folder / "model_quantized.onnx")
        meta[name] = extract_meta(sg, si, sc)
        # newarch F0 lives in ts.lf0_sd; not an extra multiplier
        if meta[name]["is_new"]:
            meta[name]["f0mul"] = 1.0
        srole = {k: role_key(sg, sc, k) for k in si}
        skey = collections.defaultdict(list)
        for k in si:
            skey[(srole[k], suffix(k), tuple(int(x) for x in si[k].shape))].append(k)
        row = {}; src_name = {}
        # dummy values for newarch-only text-side params when the voice predates them
        lf0_mu = next((t for t in ci if t.startswith("ts.lf0_mu")), None)
        lf0_sd = next((t for t in ci if t.startswith("ts.lf0_sd")), None)
        uv_w = next((t for t in ci if t.startswith("ts.uv_proj.weight")), None)
        uv_b = next((t for t in ci if t.startswith("ts.uv_proj.bias")), None)
        for k in ci:
            cshape = tuple(int(x) for x in ci[k].shape)
            if k in (lf0_mu, lf0_sd) and not meta[name]["is_new"]:
                row[k] = np.zeros((), dtype=ci[k].dtype) if k == lf0_mu else np.ones((), dtype=ci[k].dtype)
                continue
            if k in (uv_w, uv_b) and not meta[name]["is_new"]:
                row[k] = np.zeros(ci[k].shape, dtype=ci[k].dtype); continue
            if k in si and tuple(int(x) for x in si[k].shape) == cshape and not k.startswith("onnx::"):
                row[k] = si[k]; src_name[k] = k; continue
            cand = skey.get((crole[k], suffix(k), cshape))
            if cand and len(cand) == 1:
                row[k] = si[cand[0]]; src_name[k] = cand[0]; continue
            if k in ("head.k_16", "onnx::Mul_4250_16"):
                continue  # harmonic-count tensors: built separately below
            raise KeyError(f"cannot map {k} for {name}")
        rows_by_voice[name] = row
        old_names[name] = src_name
    LEGACY = {"elena","omar","gary","eda","gita","danial","arif","seri","michael","sean"}
    for name in names:
        meta[name]["legacy_head"] = name in LEGACY
    # ---------------- 2. harmonic-count tensors (K=64 except michael K=128) ----------------
    k_slot = next(k for k in ci if k == "head.k_16")
    kp_slot = next(k for k in ci if k.startswith("onnx::Mul_") and tuple(int(x) for x in ci[k].shape) == (1, 64, 1))
    # 2*pi*k tensor in michael's graph (K=128); find it by shape and values
    mm, mg, mi, mc = load(BASE / "kecil_m" / "model_quantized.onnx")
    mk16 = mi["head.k_16"]                    # (1,128,1) fp16
    mkp = None
    for nm, arr in mi.items():
        if nm != "head.k_16" and tuple(int(x) for x in arr.shape) == (1, 128, 1):
            a = arr.reshape(-1).astype(np.float32)
            if np.allclose(a, 2 * np.pi * np.arange(1, 129), rtol=1e-2):
                mkp = arr; break
    assert mkp is not None, "michael 2*pi*k tensor not found"
    kpad = np.concatenate([ci[k_slot], np.zeros((1, 64, 1), dtype=ci[k_slot].dtype)], axis=1)
    kppad = np.concatenate([ci[kp_slot], np.zeros((1, 64, 1), dtype=ci[kp_slot].dtype)], axis=1)
    k_rows = {}; kp_rows = {}
    for name in names:
        if meta[name]["K"] == 128:
            k_rows[name] = mk16; kp_rows[name] = mkp
        else:
            k_rows[name] = kpad; kp_rows[name] = kppad
    for name, folder, repo, lic in VOICES:
        rows_by_voice[name][k_slot] = k_rows[name]
        rows_by_voice[name][kp_slot] = kp_rows[name]
        assert len(rows_by_voice[name]) == len(ci), (name, len(rows_by_voice[name]), len(ci))
    # ---------------- 3. voice tables ----------------
    def table_for(slot_rows, slot):
        """Returns (table, mapping, shared) where mapping is tuple voice->row or None if shared."""
        arrs = [slot_rows[n][slot] for n in names]
        # hashable representation
        keys = []
        for a in arrs:
            a = np.ascontiguousarray(a)
            keys.append((a.dtype.str, a.shape, a.tobytes()))
        uniq = []; idx = []
        for k in keys:
            if k not in uniq:
                uniq.append(k)
            idx.append(uniq.index(k))
        if len(uniq) == 1:
            return arrs[0], None, True
        table = np.stack([arrs[idx.index(u)] for u in range(len(uniq))], axis=0)
        return table, tuple(idx), False

    # determine tables
    new_inits = []      # (name, np array)
    new_nodes = []      # helper.make_node
    replaced = set()
    tables = []         # (slot, table, mapping)
    for k in ci:
        table, mapping, shared = table_for(rows_by_voice, k)
        if shared:
            # keep canonical value (assert equal)
            assert np.array_equal(np.asarray(table), np.asarray(ci[k])), f"shared slot {k} differs from canonical"
            continue
        tables.append((k, table, mapping))
        replaced.add(k)
    # patterns -> mapping initializer + index node
    patterns = {}
    pid = 0
    for k, table, mapping in tables:
        if mapping == tuple(range(N)):
            continue
        if mapping not in patterns:
            patterns[mapping] = pid; pid += 1
    print(f"tables: {len(tables)}, shared: {len(ci)-len(tables)}, patterns: {len(patterns)}")
    # ---------------- 4. assemble graph edits ----------------
    # 4.1 inputs
    g.input.extend([
        helper.make_tensor_value_info("voice", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("f0_scale", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("energy", TensorProto.FLOAT, [1]),
    ])
    # 4.2 scalar voice index
    new_inits.append(("__mv_empty_shape", np.zeros((0,), dtype=np.int64)))
    new_nodes.append(helper.make_node("Reshape", ["voice", "__mv_empty_shape"], ["__mv_voice"]))
    # 4.3 mapping index nodes
    for mapping, p in patterns.items():
        new_inits.append((f"__mv_map_{p}", np.array(mapping, dtype=np.int64)))
        new_nodes.append(helper.make_node("Gather", [f"__mv_map_{p}", "__mv_voice"], [f"__mv_idx_{p}"], axis=0))
    # 4.4 tables + gathers
    for i, (k, table, mapping) in enumerate(tables):
        tname = f"__mv_tab_{i}"
        new_inits.append((tname, table.astype(table.dtype, copy=False)))
        idx = "__mv_voice" if mapping == tuple(range(N)) else f"__mv_idx_{patterns[mapping]}"
        new_nodes.append(helper.make_node("Gather", [tname, idx], [k], axis=0))
    # remove replaced initializers
    keep = [t for t in g.initializer if t.name not in replaced]
    del g.initializer[:]; g.initializer.extend(keep)
    # 4.5 per-voice scalars: f0mul, gain, is_new, threshold
    f0mul_tab = np.array([meta[n]["f0mul"] for n in names], dtype=np.float32)
    gain_tab = np.array([meta[n]["gain"] for n in names], dtype=np.float32)
    isnew_tab = np.array([bool(meta[n]["is_new"]) for n in names], dtype=bool)
    new_inits += [("__mv_f0mul_tab", f0mul_tab), ("__mv_gain_tab", gain_tab), ("__mv_isnew_tab", isnew_tab),
                  ("__mv_one_shape", np.ones((1,), dtype=np.int64)), ("__mv_thresh", np.array([50.0], dtype=np.float32))]
    new_nodes += [
        helper.make_node("Gather", ["__mv_f0mul_tab", "__mv_voice"], ["__mv_f0mul_s"], axis=0),
        helper.make_node("Reshape", ["__mv_f0mul_s", "__mv_one_shape"], ["__mv_f0mul"]),
        helper.make_node("Gather", ["__mv_gain_tab", "__mv_voice"], ["__mv_gain_s"], axis=0),
        helper.make_node("Reshape", ["__mv_gain_s", "__mv_one_shape"], ["__mv_gain"]),
        helper.make_node("Gather", ["__mv_isnew_tab", "__mv_voice"], ["__mv_isnew_s"], axis=0),
        helper.make_node("Reshape", ["__mv_isnew_s", "__mv_one_shape"], ["__mv_isnew"]),
    ]
    # 4.6 F0 eligibility: new-arch F0 vs raw F0, then per-voice f0mul, then f0_scale
    new_nodes += [
        helper.make_node("Where", ["__mv_isnew", "/Slice_output_0", "/Squeeze_output_0"], ["__mv_f0_base"]),
        helper.make_node("Mul", ["__mv_f0_base", "__mv_f0mul"], ["__mv_f0_mul1"]),
        helper.make_node("Mul", ["__mv_f0_mul1", "f0_scale"], ["__mv_f0_mul2"]),
        helper.make_node("Greater", ["__mv_f0_base", "__mv_thresh"], ["__mv_f0_gt"]),
        helper.make_node("Where", ["__mv_f0_gt", "__mv_f0_mul2", "__mv_f0_base"], ["__mv_f0"]),
    ]
    # rewire consumers of the canonical post-processed F0 (/Slice_output_0) to __mv_f0
    n_rewired = 0
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == "/Slice_output_0":
                n.input[i] = "__mv_f0"; n_rewired += 1
    print("rewired F0 consumers:", n_rewired)
    # 4.7 legacy head branch (old head wiring for Kucing + Michael + Sean) and output selection
    out_node = [n for n in g.node if "waveform" in n.output][0]
    out_idx = list(out_node.output).index("waveform")
    out_node.output[out_idx] = "__mv_newhead_out"
    canon_tensors = ({o for n in g.node for o in n.output} | {nm for nm, _ in new_inits}
                     | {o for n in new_nodes for o in n.output} | {i.name for i in g.input}
                     | {t.name for t in g.initializer})
    om, og, oi, oc = load(BASE / "kucing_elena" / "model_quantized.onnx")
    old_head_nodes = [n for n in og.node if n.name and n.name.startswith("/head")]
    old_head_outs = {o for n in old_head_nodes for o in n.output}
    old_out_tensor = [o.name for o in og.output][0]
    old_by_out = {o: n for n in og.node for o in n.output}
    # reverse: old (elena) initializer name -> canonical slot name
    rev = {}
    for cslot, oldnm in old_names["elena"].items():
        if oldnm is not None:
            rev[oldnm] = cslot
    oh_consts = []
    def fold_const(x):
        nd = old_by_out.get(x)
        if nd is None or nd.op_type != "Constant":
            return None
        for a in nd.attribute:
            if a.name == "value":
                arr = numpy_helper.to_array(a.t)
                nm = f"__oh_const_{len(oh_consts)}"
                oh_consts.append((nm, arr))
                return nm
        return None
    def map_old(x):
        if x == "":
            return ""
        if x == "/head/RandomNormalLike_output_0":
            return "/head/RandomNormalLike_output_0"   # share canonical noise draw
        if x == "/Squeeze_output_0":
            return "__mv_f0"
        if x in old_head_outs:
            return "__mv_oldhead_out" if x == old_out_tensor else "__oh" + x
        # constants first: same tensor names exist in the canonical graph with different values
        nd = old_by_out.get(x)
        if nd is not None and nd.op_type == "Constant":
            c = fold_const(x)
            if c is not None:
                return c
        # old unnamed weight tensor -> canonical slot stem
        for suf in ("_q", "_s16", "_z", "_16"):
            if x + suf in rev:
                cslot = rev[x + suf]
                cand = cslot[:-len(suf)] if cslot.endswith(suf) else cslot
                if cand in canon_tensors:
                    return cand
        if x in old_head_outs:
            return "__mv_oldhead_out" if x == old_out_tensor else "__oh" + x
        if x in canon_tensors:
            return x
        raise KeyError(f"old-head external input not mapped: {x}")
    new_oh_nodes = []
    for j, n in enumerate(old_head_nodes):
        if n.op_type == "RandomNormalLike":
            continue  # shared canonical noise
        nn = copy.deepcopy(n)
        nn.name = "__oh__" + (n.name or f"n{j}")
        nn.input[:] = [map_old(x) for x in n.input]
        outs = []
        for o in n.output:
            if o == old_out_tensor: outs.append("__mv_oldhead_out")
            elif n.name == "/head/Cast_1" and o == "/head/Cast_1_output_0": outs.append("__oh/head/Cast_1_f32_out")
            elif n.name == "/head/Slice_27" and o == "/head/Slice_27_output_0": outs.append("__oh/head/Slice_27_id_out")
            else: outs.append("__oh" + o)
        nn.output[:] = outs
        new_oh_nodes.append(nn)
    print("legacy head nodes copied:", len(new_oh_nodes), "constants folded:", len(oh_consts))
    new_inits += oh_consts
    new_nodes += new_oh_nodes
    # 4.7a Sean's export computes the phase accumulator in float64. Add that chain for sean only
    # and select its Cast_1 output (after the cast back to float32) for the legacy head.
    sm2, sg2, si2, sc2 = load(BASE / "kecil_s" / "model_quantized.onnx")
    s_by_out = {o: n for n in sg2.node for o in n.output}
    STOP = {"/Squeeze_output_0", "/decode.3/Mul_output_0"}
    s_order = {id(n): i for i, n in enumerate(sg2.node)}
    need = []; seen = set(); stack = ["/head/Cast_1_output_0"]
    while stack:
        t = stack.pop(); n = s_by_out.get(t)
        if n is None or id(n) in seen:
            continue
        seen.add(id(n)); need.append(n)
        for x in n.input:
            if x == "" or x in STOP:
                continue
            if x in s_by_out:
                stack.append(x)
    need.sort(key=lambda n: s_order[id(n)])
    rev_sean = {oldnm: cslot for cslot, oldnm in old_names["sean"].items() if oldnm is not None}
    oh64_consts = []
    def map_old64(x):
        if x == "": return ""
        if x == "/Squeeze_output_0": return "__mv_f0"
        if x == "/decode.3/Mul_output_0": return x
        nd = s_by_out.get(x)
        if nd is not None and id(nd) in seen and nd.op_type != "Constant":
            return "__oh64" + x
        if nd is not None and nd.op_type == "Constant":
            for a in nd.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    nm = f"__oh64_const_{len(oh64_consts)}"
                    oh64_consts.append((nm, arr)); return nm
        if x in canon_tensors:
            return x
        for suf in ("_q", "_s16", "_z", "_16"):
            if x + suf in rev_sean:
                cslot = rev_sean[x + suf]
                cand = cslot[:-len(suf)] if cslot.endswith(suf) else cslot
                if cand in canon_tensors:
                    return cand
        raise KeyError(f"sean-phase external not mapped: {x}")
    oh64_nodes = []
    for j, n in enumerate(need):
        nn = copy.deepcopy(n)
        nn.name = "__oh64__" + (n.name or f"n{j}")
        nn.input[:] = [map_old64(x) for x in n.input]
        nn.output[:] = ["__oh64" + o for o in n.output]
        oh64_nodes.append(nn)
    print("sean float64 phase chain nodes:", len(oh64_nodes), "consts:", len(oh64_consts))
    new_inits += oh64_consts
    new_nodes += oh64_nodes
    sean_tab = np.array([n == "sean" for n in names], dtype=bool)
    new_inits += [("__mv_sean_tab", sean_tab)]
    new_nodes += [
        helper.make_node("Gather", ["__mv_sean_tab", "__mv_voice"], ["__mv_sean_s"], axis=0),
        helper.make_node("Reshape", ["__mv_sean_s", "__mv_one_shape"], ["__mv_sean"]),
        helper.make_node("Where", ["__mv_sean", "__oh64/head/Cast_1_output_0", "__oh/head/Cast_1_f32_out"],
                         ["__oh/head/Cast_1_output_0"]),
    ]
    # 4.7a2 Sean's export also reverses the noise before the burst STFT
    # (Slice_27 is Slice(start=-1, step=-1) there; Identity in the older exports).
    new_inits += [
        ("__mv_rev_start", np.array([-1], dtype=np.int64)),
        ("__mv_rev_end", np.array([-9223372036854775807], dtype=np.int64)),
        ("__mv_rev_axes", np.array([-1], dtype=np.int64)),
        ("__mv_rev_steps", np.array([-1], dtype=np.int64)),
    ]
    new_nodes += [
        helper.make_node("Slice", ["/head/RandomNormalLike_output_0", "__mv_rev_start", "__mv_rev_end",
                                   "__mv_rev_axes", "__mv_rev_steps"], ["__oh/head/Slice_27_sean_out"]),
        helper.make_node("Where", ["__mv_sean", "__oh/head/Slice_27_sean_out", "__oh/head/Slice_27_id_out"],
                         ["__oh/head/Slice_27_output_0"]),
    ]
    # 4.7b select head by voice, then gain + energy
    legacy_tab = np.array([bool(meta[n]["legacy_head"]) for n in names], dtype=bool)
    new_inits += [("__mv_legacy_tab", legacy_tab)]
    new_nodes += [
        helper.make_node("Gather", ["__mv_legacy_tab", "__mv_voice"], ["__mv_legacy_s"], axis=0),
        helper.make_node("Reshape", ["__mv_legacy_s", "__mv_one_shape"], ["__mv_legacy"]),
        helper.make_node("Where", ["__mv_legacy", "__mv_oldhead_out", "__mv_newhead_out"], ["__mv_headout"]),
        helper.make_node("Mul", ["__mv_headout", "__mv_gain"], ["__mv_out1"]),
        helper.make_node("Mul", ["__mv_out1", "energy"], ["waveform"]),
    ]
    # 4.8 add inits/nodes and topologically sort
    g.initializer.extend([numpy_helper.from_array(arr, nm) for nm, arr in new_inits])
    g.node.extend(new_nodes)
    # topo sort (stable)
    import heapq
    nodes = list(g.node)
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            prod[o] = i
    deps = [set() for _ in nodes]; users = [set() for _ in nodes]
    for i, n in enumerate(nodes):
        for x in n.input:
            j = prod.get(x)
            if j is not None and j != i:
                deps[i].add(j); users[j].add(i)
    heap = [i for i in range(len(nodes)) if not deps[i]]
    heapq.heapify(heap); order = []
    while heap:
        i = heapq.heappop(heap); order.append(i)
        for u in sorted(users[i]):
            deps[u].discard(i)
            if not deps[u]:
                heapq.heappush(heap, u)
    assert len(order) == len(nodes), "cycle in graph"
    del g.node[:]; g.node.extend([nodes[i] for i in order])
    onnx.checker.check_model(cm)
    onnx.save(cm, str(out_path))
    info = {
        "model": Path(out_path).name, "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "voices": [{"index": i, "name": n, "repo": r, "license": l,
                    **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in meta[n].items()}}
                   for i, (n, f, r, l) in enumerate(VOICES)],
        "inputs": ["input_ids", "speed", "voice", "f0_scale", "energy"],
        "notes": "f0_scale=energy=1.0 reproduces each source base model; voice row order = voices[].index; legacy_head voices use the original head wiring, the others the FIX-H head of Yati v0.4.1+/v0.5",
    }
    Path(meta_out).write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("wrote", out_path, info["size_mb"], "MB;", meta_out)

if __name__ == "__main__":
    build()
