/* Offline real-weight inference engine for contrast_sphere_100_25_exp_event_4_128_gridpast1.
 * Pure JavaScript (browser <script> and Node require), zero external dependencies, no I/O.
 * Exposes globalThis.NestedEngine.create(weights) -> { predict(ids, qOverride = null) }.
 */
(function (root) {
  "use strict";

  const VOCAB = 116;
  const DIM = 128;
  const LAYERS = 2;
  const HEADS = 4;
  const HEAD_DIM = 32;
  const HALF_HEAD_DIM = 16;
  const RANK = 64;
  const SPAN = 35;
  const EXPERTS = 4;
  const SALIENT_DIM = 128;
  const LAG_WINDOW = 9;

  const NORM_EPS = 1e-6;
  const SALIENT_RMS_EPS = 1e-5;
  const CONTRAST_SCALE = 1.0;
  const CONTRAST_FLOOR = 0.25;
  const CONTRAST_BETA = (CONTRAST_SCALE * Math.sqrt(EXPERTS - 1)) / EXPERTS;
  const LOG_EXPERTS = Math.log(EXPERTS);
  const INV_SQRT_HEAD_DIM = 1.0 / Math.sqrt(HEAD_DIM);
  const INV_SQRT_RANK = 1.0 / Math.sqrt(RANK);

  // Precompute RoPE cos/sin tables [SPAN, HALF_HEAD_DIM] matching model.py LM.__init__.
  const ROPE_COS = new Float64Array(SPAN * HALF_HEAD_DIM);
  const ROPE_SIN = new Float64Array(SPAN * HALF_HEAD_DIM);
  (function initRope() {
    const invFreq = new Float64Array(HALF_HEAD_DIM);
    for (let m = 0; m < HALF_HEAD_DIM; m++) {
      invFreq[m] = 1.0 / Math.pow(10000.0, (2 * m) / HEAD_DIM);
    }
    for (let t = 0; t < SPAN; t++) {
      const base = t * HALF_HEAD_DIM;
      for (let m = 0; m < HALF_HEAD_DIM; m++) {
        const angle = t * invFreq[m];
        ROPE_COS[base + m] = Math.cos(angle);
        ROPE_SIN[base + m] = Math.sin(angle);
      }
    }
  })();

  function shapeProduct(shape) {
    let prod = 1;
    for (let i = 0; i < shape.length; i++) {
      const d = shape[i];
      if (!Number.isInteger(d) || d < 0) {
        throw new RangeError("Invalid tensor shape dimension: " + String(d));
      }
      prod *= d;
    }
    return prod;
  }

  function shapesEqual(actual, expected) {
    if (!Array.isArray(actual) || actual.length !== expected.length) {
      return false;
    }
    for (let i = 0; i < expected.length; i++) {
      if (actual[i] !== expected[i]) return false;
    }
    return true;
  }

  function validateEntry(weights, name) {
    if (!Object.prototype.hasOwnProperty.call(weights, name) || !weights[name]) {
      throw new Error("Missing required weight tensor: " + name);
    }
    const entry = weights[name];
    if (!Array.isArray(entry.shape)) {
      throw new TypeError("Weight " + name + " must have an Array shape");
    }
    const data = entry.data;
    if (!(data instanceof Float32Array)) {
      throw new TypeError("Weight " + name + " data must be a Float32Array");
    }
    const expectedLen = shapeProduct(entry.shape);
    if (data.length !== expectedLen) {
      throw new RangeError(
        "Weight " + name + " data length " + data.length + " does not match shape [" + entry.shape.join(",") + "]"
      );
    }
    return entry;
  }

  function getTensor(weights, name, expectedShape) {
    const entry = validateEntry(weights, name);
    if (!shapesEqual(entry.shape, expectedShape)) {
      throw new RangeError(
        "Weight " + name + " expected shape [" + expectedShape.join(",") + "], got [" + entry.shape.join(",") + "]"
      );
    }
    return entry.data;
  }

  function getScalar(weights, name) {
    const entry = validateEntry(weights, name);
    if (!(shapesEqual(entry.shape, []) || shapesEqual(entry.shape, [1]))) {
      throw new RangeError(
        "Scalar weight " + name + " expected shape [] or [1], got [" + entry.shape.join(",") + "]"
      );
    }
    return entry.data[0];
  }

  function getOptionalBias(weights, name, outDim) {
    if (!Object.prototype.hasOwnProperty.call(weights, name) || weights[name] == null) {
      return null;
    }
    return getTensor(weights, name, [outDim]);
  }

  function rmsNormBatch(x, weight, T, D, eps, out) {
    for (let t = 0; t < T; t++) {
      const off = t * D;
      let ss = 0.0;
      for (let d = 0; d < D; d++) {
        const v = x[off + d];
        ss += v * v;
      }
      const invRms = 1.0 / Math.sqrt(ss / D + eps);
      for (let d = 0; d < D; d++) {
        out[off + d] = x[off + d] * invRms * weight[d];
      }
    }
  }

  function linearBatch(x, w, b, T, inDim, outDim, out) {
    for (let t = 0; t < T; t++) {
      const xOff = t * inDim;
      const yOff = t * outDim;
      for (let o = 0; o < outDim; o++) {
        const wOff = o * inDim;
        let acc = b !== null ? b[o] : 0.0;
        for (let i = 0; i < inDim; i++) {
          acc += x[xOff + i] * w[wOff + i];
        }
        out[yOff + o] = acc;
      }
    }
  }

  function softplus(y) {
    if (y > 30.0) return y;
    if (y < -40.0) return Math.exp(y);
    return Math.log1p(Math.exp(y));
  }

  function sigmoid(y) {
    if (y >= 0.0) {
      const ez = Math.exp(-y);
      return 1.0 / (1.0 + ez);
    }
    const ez = Math.exp(y);
    return ez / (1.0 + ez);
  }

  function create(weights) {
    if (weights === null || typeof weights !== "object") {
      throw new TypeError("weights must be a non-null dictionary object");
    }

    const tokEmb = getTensor(weights, "tok_emb.weight", [VOCAB, DIM]);
    const lmHeadWeight =
      Object.prototype.hasOwnProperty.call(weights, "lm_head.weight") && weights["lm_head.weight"] != null
        ? getTensor(weights, "lm_head.weight", [VOCAB, DIM])
        : tokEmb;
    const lmHeadBias = getOptionalBias(weights, "lm_head.bias", VOCAB);

    // Infer SwiGLU hidden width from weights instead of assuming a single constant.
    const gate0Entry = validateEntry(weights, "blocks.0.ffn.w_gate.weight");
    if (gate0Entry.shape.length !== 2 || gate0Entry.shape[1] !== DIM || gate0Entry.shape[0] < 1) {
      throw new RangeError("Invalid blocks.0.ffn.w_gate.weight shape: [" + gate0Entry.shape.join(",") + "]");
    }
    const ffnHidden = gate0Entry.shape[0];

    const blocks = new Array(LAYERS);
    for (let l = 0; l < LAYERS; l++) {
      const p = "blocks." + l + ".";
      blocks[l] = {
        norm1: getTensor(weights, p + "norm1.weight", [DIM]),
        qkvW: getTensor(weights, p + "attn.qkv.weight", [3 * DIM, DIM]),
        qkvB: getOptionalBias(weights, p + "attn.qkv.bias", 3 * DIM),
        outW: getTensor(weights, p + "attn.out_proj.weight", [DIM, DIM]),
        outB: getOptionalBias(weights, p + "attn.out_proj.bias", DIM),
        norm2: getTensor(weights, p + "norm2.weight", [DIM]),
        gateW: getTensor(weights, p + "ffn.w_gate.weight", [ffnHidden, DIM]),
        gateB: getOptionalBias(weights, p + "ffn.w_gate.bias", ffnHidden),
        upW: getTensor(weights, p + "ffn.w_up.weight", [ffnHidden, DIM]),
        upB: getOptionalBias(weights, p + "ffn.w_up.bias", ffnHidden),
        downW: getTensor(weights, p + "ffn.w_down.weight", [DIM, ffnHidden]),
        downB: getOptionalBias(weights, p + "ffn.w_down.bias", DIM),
      };
    }
    const finalNorm = getTensor(weights, "norm.weight", [DIM]);

    // Pointer memory parameters (gridpast1: parts=1, local=False, grid=True, feedback=True, sharp=True).
    const memQW = getTensor(weights, "mem_q.weight", [RANK, DIM]);
    const memQB = getOptionalBias(weights, "mem_q.bias", RANK);
    const memKW = getTensor(weights, "mem_k.weight", [RANK, 2 * DIM]);
    const memKB = getOptionalBias(weights, "mem_k.bias", RANK);
    const memSlope = getScalar(weights, "mem_slope");
    const routeHeadW = getTensor(weights, "route_head.weight", [2, DIM]);
    const routeHeadB = getOptionalBias(weights, "route_head.bias", 2);
    const offsets = getTensor(weights, "offsets", [1, 1, 9, 9]);
    const gain = getScalar(weights, "gain");
    const trust = getScalar(weights, "trust");
    const reliability = getScalar(weights, "reliability");

    // Salient / Queries / OperatorMemory / Innovation / ContrastRoute parameters.
    const salientU = getTensor(weights, "salient_u", [VOCAB, SALIENT_DIM]);
    const salientWW = getTensor(weights, "salient_w.weight", [1, DIM]);
    const salientWB = getOptionalBias(weights, "salient_w.bias", 1);
    const queryWriteA = getScalar(weights, "query_write_a");
    const queryWriteB = getScalar(weights, "query_write_b");
    const queryQ = getTensor(weights, "query_q", [VOCAB, EXPERTS]);
    const queryK = getTensor(weights, "query_k", [LAG_WINDOW]);
    const opBothW = getTensor(weights, "operator_both.weight", [EXPERTS, DIM]);
    const opBothB = getOptionalBias(weights, "operator_both.bias", EXPERTS);
    const opA = getTensor(weights, "operator_a", [EXPERTS, SALIENT_DIM, SALIENT_DIM]);

    // Reusable FP64 scratch buffers sized for max SPAN to minimize GC churn.
    const hBuf = new Float64Array(SPAN * DIM);
    const normBuf = new Float64Array(SPAN * DIM);
    const qkvBuf = new Float64Array(SPAN * 3 * DIM);
    const qRot = new Float64Array(SPAN * DIM);
    const kRot = new Float64Array(SPAN * DIM);
    const vBuf = new Float64Array(SPAN * DIM);
    const attnCtx = new Float64Array(SPAN * DIM);
    const projBuf = new Float64Array(SPAN * DIM);
    const ffnGate = new Float64Array(SPAN * ffnHidden);
    const ffnUp = new Float64Array(SPAN * ffnHidden);
    const ffnMid = new Float64Array(SPAN * ffnHidden);
    const attnScores = new Float64Array(SPAN);

    const logitsBuf = new Float64Array(SPAN * VOCAB);
    const logpBuf = new Float64Array(SPAN * VOCAB);
    const probCommonBuf = new Float64Array(SPAN * VOCAB);

    const routerBuf = new Float64Array(SPAN * 2);
    const memKIn = new Float64Array(SPAN * 2 * DIM);
    const memQBuf = new Float64Array(SPAN * RANK);
    const memKBuf = new Float64Array(SPAN * RANK);
    const ptrScore = new Float64Array(SPAN * SPAN);
    const ptrAttnPrior = new Float64Array(SPAN * SPAN);
    const ptrAttn = new Float64Array(SPAN * SPAN);
    const ptrGate = new Float64Array(SPAN * 2);

    const gammaBuf = new Float64Array(SPAN);
    const writeBuf = new Float64Array(SPAN);
    const sLast = new Float64Array(SALIENT_DIM);
    const uLast = new Float64Array(SALIENT_DIM);
    const mixedBuf = new Float64Array(SALIENT_DIM);
    const zPrime = new Float64Array(VOCAB);
    const pRevised = new Float64Array(VOCAB);

    function predict(ids, qOverride = null) {
      if (!Array.isArray(ids)) {
        throw new TypeError("ids must be an Array of token IDs");
      }
      const T = ids.length;
      if (T < 1 || T > SPAN) {
        throw new RangeError("ids length must be in [1, " + SPAN + "], got " + T);
      }
      for (let t = 0; t < T; t++) {
        const tok = ids[t];
        if (typeof tok !== "number" || !Number.isInteger(tok) || tok < 0 || tok >= VOCAB) {
          throw new RangeError("Invalid token ID at index " + t + ": " + String(tok));
        }
      }

      let overrideArr = null;
      if (qOverride !== null && qOverride !== undefined) {
        if (!Array.isArray(qOverride) || qOverride.length !== EXPERTS) {
          throw new RangeError("qOverride must be an Array of length " + EXPERTS);
        }
        overrideArr = new Float64Array(EXPERTS);
        for (let e = 0; e < EXPERTS; e++) {
          const val = qOverride[e];
          if (typeof val !== "number" || !Number.isFinite(val)) {
            throw new RangeError("qOverride[" + e + "] must be a finite number");
          }
          overrideArr[e] = val;
        }
      }

      // 1. Token embedding lookup.
      for (let t = 0; t < T; t++) {
        const embOff = ids[t] * DIM;
        const hOff = t * DIM;
        for (let d = 0; d < DIM; d++) {
          hBuf[hOff + d] = tokEmb[embOff + d];
        }
      }

      // 2. Two causal Transformer blocks (Pre-RMSNorm + RoPE SDPA + SwiGLU).
      for (let l = 0; l < LAYERS; l++) {
        const blk = blocks[l];

        rmsNormBatch(hBuf, blk.norm1, T, DIM, NORM_EPS, normBuf);
        linearBatch(normBuf, blk.qkvW, blk.qkvB, T, DIM, 3 * DIM, qkvBuf);

        // Split Q, K, V and apply half-split RoPE to Q and K.
        for (let t = 0; t < T; t++) {
          const qkvOff = t * 3 * DIM;
          const ropeOff = t * HALF_HEAD_DIM;
          const hOff = t * DIM;
          for (let hd = 0; hd < HEADS; hd++) {
            const hdOff = hd * HEAD_DIM;
            const qBase = qkvOff + hdOff;
            const kBase = qkvOff + DIM + hdOff;
            const vBase = qkvOff + 2 * DIM + hdOff;
            const dstBase = hOff + hdOff;
            for (let m = 0; m < HALF_HEAD_DIM; m++) {
              const c = ROPE_COS[ropeOff + m];
              const s = ROPE_SIN[ropeOff + m];
              const q1 = qkvBuf[qBase + m];
              const q2 = qkvBuf[qBase + HALF_HEAD_DIM + m];
              qRot[dstBase + m] = q1 * c - q2 * s;
              qRot[dstBase + HALF_HEAD_DIM + m] = q2 * c + q1 * s;

              const k1 = qkvBuf[kBase + m];
              const k2 = qkvBuf[kBase + HALF_HEAD_DIM + m];
              kRot[dstBase + m] = k1 * c - k2 * s;
              kRot[dstBase + HALF_HEAD_DIM + m] = k2 * c + k1 * s;

              vBuf[dstBase + m] = qkvBuf[vBase + m];
              vBuf[dstBase + HALF_HEAD_DIM + m] = qkvBuf[vBase + HALF_HEAD_DIM + m];
            }
          }
        }

        // Causal multi-head attention.
        for (let t = 0; t < T; t++) {
          const tOff = t * DIM;
          for (let hd = 0; hd < HEADS; hd++) {
            const hdOff = hd * HEAD_DIM;
            const qBase = tOff + hdOff;
            let maxS = -Infinity;
            for (let j = 0; j <= t; j++) {
              const kBase = j * DIM + hdOff;
              let dot = 0.0;
              for (let d = 0; d < HEAD_DIM; d++) {
                dot += qRot[qBase + d] * kRot[kBase + d];
              }
              const sc = dot * INV_SQRT_HEAD_DIM;
              attnScores[j] = sc;
              if (sc > maxS) maxS = sc;
            }
            let sumExp = 0.0;
            for (let j = 0; j <= t; j++) {
              const ex = Math.exp(attnScores[j] - maxS);
              attnScores[j] = ex;
              sumExp += ex;
            }
            const invSum = 1.0 / sumExp;
            for (let d = 0; d < HEAD_DIM; d++) {
              let acc = 0.0;
              for (let j = 0; j <= t; j++) {
                acc += attnScores[j] * invSum * vBuf[j * DIM + hdOff + d];
              }
              attnCtx[tOff + hdOff + d] = acc;
            }
          }
        }

        linearBatch(attnCtx, blk.outW, blk.outB, T, DIM, DIM, projBuf);
        for (let i = 0; i < T * DIM; i++) {
          hBuf[i] += projBuf[i];
        }

        // SwiGLU FFN.
        rmsNormBatch(hBuf, blk.norm2, T, DIM, NORM_EPS, normBuf);
        linearBatch(normBuf, blk.gateW, blk.gateB, T, DIM, ffnHidden, ffnGate);
        linearBatch(normBuf, blk.upW, blk.upB, T, DIM, ffnHidden, ffnUp);
        for (let i = 0; i < T * ffnHidden; i++) {
          const g = ffnGate[i];
          ffnMid[i] = g * sigmoid(g) * ffnUp[i];
        }
        linearBatch(ffnMid, blk.downW, blk.downB, T, ffnHidden, DIM, projBuf);
        for (let i = 0; i < T * DIM; i++) {
          hBuf[i] += projBuf[i];
        }
      }

      // 3. Final RMSNorm and unrevised common vocabulary logits / log-probs / probs.
      rmsNormBatch(hBuf, finalNorm, T, DIM, NORM_EPS, hBuf);
      linearBatch(hBuf, lmHeadWeight, lmHeadBias, T, DIM, VOCAB, logitsBuf);
      for (let t = 0; t < T; t++) {
        const off = t * VOCAB;
        let maxZ = -Infinity;
        for (let v = 0; v < VOCAB; v++) {
          const val = logitsBuf[off + v];
          if (val > maxZ) maxZ = val;
        }
        let sumExp = 0.0;
        for (let v = 0; v < VOCAB; v++) {
          const ex = Math.exp(logitsBuf[off + v] - maxZ);
          probCommonBuf[off + v] = ex;
          sumExp += ex;
        }
        const logZ = maxZ + Math.log(sumExp);
        const invSum = 1.0 / sumExp;
        for (let v = 0; v < VOCAB; v++) {
          logpBuf[off + v] = logitsBuf[off + v] - logZ;
          probCommonBuf[off + v] *= invSum;
        }
      }

      // 4. Causal pointer memory + gridpast1 addressing (LM.memory + Predictor.address).
      linearBatch(hBuf, routeHeadW, routeHeadB, T, DIM, 2, routerBuf);
      for (let t = 0; t < T; t++) {
        const kOff = t * 2 * DIM;
        const hOff = t * DIM;
        for (let d = 0; d < DIM; d++) {
          memKIn[kOff + d] = hBuf[hOff + d];
          memKIn[kOff + DIM + d] = t > 0 ? hBuf[(t - 1) * DIM + d] : 0.0;
        }
      }
      linearBatch(hBuf, memQW, memQB, T, DIM, RANK, memQBuf);
      linearBatch(memKIn, memKW, memKB, T, 2 * DIM, RANK, memKBuf);

      // Pairwise causal scores + log-distance slope + 2D grid cross-correlation.
      for (let t = 0; t < T; t++) {
        const qOff = t * RANK;
        const rowOff = t * T;
        let maxS = -Infinity;
        for (let j = 0; j <= t; j++) {
          const kOff = j * RANK;
          let dot = 0.0;
          for (let d = 0; d < RANK; d++) {
            dot += memQBuf[qOff + d] * memKBuf[kOff + d];
          }
          let sc = dot * INV_SQRT_RANK - memSlope * Math.log1p(t - j);

          // F.conv2d(same.tril(-1), 16 * offsets, padding=(8, 4))[:, :, :T].
          let gridResp = 0.0;
          for (let u = 0; u < 9; u++) {
            const i = t + u - 8;
            if (i <= 0 || i >= T) continue;
            const xi = ids[i];
            const uOff = u * 9;
            for (let v = 0; v < 9; v++) {
              const k = j + v - 4;
              if (k < 0 || k >= i) continue;
              if (xi === ids[k]) {
                gridResp += 16.0 * offsets[uOff + v];
              }
            }
          }
          sc += gridResp;
          ptrScore[rowOff + j] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sumExp = 0.0;
        for (let j = 0; j <= t; j++) {
          const ex = Math.exp(ptrScore[rowOff + j] - maxS);
          ptrAttnPrior[rowOff + j] = ex;
          sumExp += ex;
        }
        const invSum = 1.0 / sumExp;
        for (let j = 0; j <= t; j++) {
          ptrAttnPrior[rowOff + j] *= invSum;
        }
        for (let j = t + 1; j < T; j++) {
          ptrAttnPrior[rowOff + j] = 0.0;
        }
      }

      // Prequential feedback + sharp concentration + 2-way pointer gate.
      for (let t = 0; t < T; t++) {
        const rowOff = t * T;
        let zSum = 0.0;
        if (t === 0) {
          ptrAttn[0] = ptrAttnPrior[0];
          zSum = ptrAttn[0];
        } else {
          const prevRowOff = (t - 1) * T;
          const xCur = ids[t];
          const revealed = logpBuf[(t - 1) * VOCAB + xCur];
          // j = 0 always has evidence = 0 (padded left column).
          ptrAttn[rowOff] = ptrAttnPrior[rowOff];
          zSum = ptrAttn[rowOff];
          for (let j = 1; j <= t; j++) {
            let mult = 1.0;
            if (xCur === ids[j - 1]) {
              const priorLog = Math.log(Math.max(ptrAttnPrior[prevRowOff + (j - 1)], 1e-30));
              const ev = softplus(priorLog - revealed);
              let gEv = gain * ev;
              if (gEv > 20.0) gEv = 20.0;
              else if (gEv < -20.0) gEv = -20.0;
              mult = Math.exp(gEv);
            }
            const rawVal = ptrAttnPrior[rowOff + j] * mult;
            ptrAttn[rowOff + j] = rawVal;
            zSum += rawVal;
          }
        }
        const zSafe = Math.max(zSum, 1e-20);
        const invZ = 1.0 / zSafe;
        let sqSum = 0.0;
        for (let j = 0; j <= t; j++) {
          const aj = ptrAttn[rowOff + j] * invZ;
          ptrAttn[rowOff + j] = aj;
          sqSum += aj * aj;
        }
        for (let j = t + 1; j < T; j++) {
          ptrAttn[rowOff + j] = 0.0;
        }

        const addFeedback = trust * Math.log(zSafe);
        const peak = Math.log(Math.max(sqSum * (t + 1), 1.0));
        const addTotal = addFeedback + reliability * peak;

        const r0 = routerBuf[t * 2];
        const r1 = routerBuf[t * 2 + 1] + addTotal;
        const m = r0 > r1 ? r0 : r1;
        const e0 = Math.exp(r0 - m);
        const e1 = Math.exp(r1 - m);
        const invE = 1.0 / (e0 + e1);
        ptrGate[t * 2] = e0 * invE;
        ptrGate[t * 2 + 1] = e1 * invE;
      }

      // 5. Public posterior gamma (using unrevised common + updated pointer) and exp/event write.
      gammaBuf[0] = 1.0;
      writeBuf[0] = 1.0;
      for (let t = 1; t < T; t++) {
        const tok = ids[t];
        const prevLpOff = (t - 1) * VOCAB;
        const prevRowOff = (t - 1) * T;
        const bLogp = logpBuf[prevLpOff + tok];

        let ptrProb = 0.0;
        for (let j = 0; j < t; j++) {
          if (ids[j] === tok) {
            ptrProb += ptrAttn[prevRowOff + j];
          }
        }
        const g0 = ptrGate[(t - 1) * 2];
        const g1 = ptrGate[(t - 1) * 2 + 1];
        if (ptrProb <= 0.0) {
          gammaBuf[t] = 1.0;
        } else {
          const w0 = Math.log(Math.max(g0, 1e-35)) + bLogp;
          const w1 = Math.log(Math.max(g1, 1e-35)) + Math.log(Math.max(ptrProb, 1e-35));
          const m = w0 > w1 ? w0 : w1;
          const e0 = Math.exp(w0 - m);
          const e1 = Math.exp(w1 - m);
          gammaBuf[t] = e0 / (e0 + e1);
        }

        let negEntropy = 0.0;
        for (let v = 0; v < VOCAB; v++) {
          negEntropy += probCommonBuf[prevLpOff + v] * logpBuf[prevLpOff + v];
        }
        const excess = negEntropy - bLogp;
        let arg = 2.0 * (queryWriteA * excess + queryWriteB);
        if (arg > 5.0) arg = 5.0;
        else if (arg < -5.0) arg = -5.0;
        writeBuf[t] = gammaBuf[t] * Math.exp(arg);
      }

      // Shared accumulated state S and RMS-normalized u at final position T - 1 (content='event').
      sLast.fill(0.0);
      for (let t = 0; t < T; t++) {
        const wt = writeBuf[t];
        const uOff = ids[t] * SALIENT_DIM;
        for (let k = 0; k < SALIENT_DIM; k++) {
          sLast[k] += wt * salientU[uOff + k];
        }
      }
      let sMs = 0.0;
      for (let k = 0; k < SALIENT_DIM; k++) {
        sMs += sLast[k] * sLast[k];
      }
      const invSRms = 1.0 / Math.sqrt(sMs / SALIENT_DIM + SALIENT_RMS_EPS);
      for (let k = 0; k < SALIENT_DIM; k++) {
        uLast[k] = sLast[k] * invSRms;
      }

      // 6. Dual-source contrast_sphere_100_25 routing at final position tLast = T - 1.
      const tLast = T - 1;
      const hLastOff = tLast * DIM;
      let swLogit = salientWB !== null ? salientWB[0] : 0.0;
      for (let d = 0; d < DIM; d++) {
        swLogit += hBuf[hLastOff + d] * salientWW[d];
      }
      const cMass = sigmoid(-swLogit + LOG_EXPERTS);

      // Causal lag convolution z_q over only the last LAG_WINDOW positions.
      const zq = new Float64Array(EXPERTS);
      const maxLag = T < LAG_WINDOW ? T : LAG_WINDOW;
      for (let lag = 0; lag < maxLag; lag++) {
        const pos = tLast - lag;
        const kw = queryK[lag];
        const qTokOff = ids[pos] * EXPERTS;
        if (pos === 0) {
          for (let e = 0; e < EXPERTS; e++) {
            zq[e] += kw * queryQ[qTokOff + e];
          }
        } else {
          const prevPOff = (pos - 1) * VOCAB;
          for (let e = 0; e < EXPERTS; e++) {
            let expQ = 0.0;
            for (let v = 0; v < VOCAB; v++) {
              expQ += probCommonBuf[prevPOff + v] * queryQ[v * EXPERTS + e];
            }
            zq[e] += kw * (queryQ[qTokOff + e] - expQ);
          }
        }
      }

      const routeLogits = new Float64Array(EXPERTS);
      for (let e = 0; e < EXPERTS; e++) {
        const obOff = e * DIM;
        let ob = opBothB !== null ? opBothB[e] : 0.0;
        for (let d = 0; d < DIM; d++) {
          ob += hBuf[hLastOff + d] * opBothW[obOff + d];
        }
        routeLogits[e] = 8.0 * zq[e] + ob;
      }

      // contrasts(routeLogits, "sphere", scale=1.0, floor=0.25).
      const meanL = (routeLogits[0] + routeLogits[1] + routeLogits[2] + routeLogits[3]) / EXPERTS;
      const centered = new Float64Array(EXPERTS);
      let msL = 0.0;
      for (let e = 0; e < EXPERTS; e++) {
        const ce = routeLogits[e] - meanL;
        centered[e] = ce;
        msL += ce * ce;
      }
      const denomL = Math.sqrt(msL / EXPERTS + CONTRAST_FLOOR * CONTRAST_FLOOR);
      const qOrig = new Array(EXPERTS);
      for (let e = 0; e < EXPERTS; e++) {
        qOrig[e] = 1.0 / EXPERTS + CONTRAST_BETA * (centered[e] / denomL);
      }

      const qUse = overrideArr !== null ? overrideArr : qOrig;

      // 7. Operator revise: mixed = sum_e (c * qUse[e]) * (uLast @ operator_a[e]).
      mixedBuf.fill(0.0);
      for (let e = 0; e < EXPERTS; e++) {
        const re = cMass * qUse[e];
        const eOff = e * SALIENT_DIM * SALIENT_DIM;
        for (let i = 0; i < SALIENT_DIM; i++) {
          const factor = re * uLast[i];
          const rowOff = eOff + i * SALIENT_DIM;
          for (let j = 0; j < SALIENT_DIM; j++) {
            mixedBuf[j] += factor * opA[rowOff + j];
          }
        }
      }

      const lastZOff = tLast * VOCAB;
      let maxZp = -Infinity;
      for (let v = 0; v < VOCAB; v++) {
        const uOff = v * SALIENT_DIM;
        let delta = 0.0;
        for (let j = 0; j < SALIENT_DIM; j++) {
          delta += mixedBuf[j] * salientU[uOff + j];
        }
        const zp = logitsBuf[lastZOff + v] + 2.0 * delta;
        zPrime[v] = zp;
        if (zp > maxZp) maxZp = zp;
      }
      let sumZp = 0.0;
      for (let v = 0; v < VOCAB; v++) {
        const ex = Math.exp(zPrime[v] - maxZp);
        pRevised[v] = ex;
        sumZp += ex;
      }
      const invSumZp = 1.0 / sumZp;
      for (let v = 0; v < VOCAB; v++) {
        pRevised[v] *= invSumZp;
      }

      // 8. Final pointer mixture distribution at tLast = T - 1.
      const g0Last = ptrGate[tLast * 2];
      const g1Last = ptrGate[tLast * 2 + 1];
      const lastPtrOff = tLast * T;
      const probability = new Array(VOCAB);
      const base = new Array(VOCAB);
      for (let v = 0; v < VOCAB; v++) {
        probability[v] = g0Last * pRevised[v];
        base[v] = probCommonBuf[lastZOff + v];
      }
      for (let j = 0; j < T; j++) {
        probability[ids[j]] += g1Last * ptrAttn[lastPtrOff + j];
      }

      const write = new Array(T);
      for (let t = 0; t < T; t++) {
        write[t] = writeBuf[t];
      }

      return {
        probability: probability,
        base: base,
        q: qOrig,
        c: cMass,
        gate: [g0Last, g1Last],
        write: write,
      };
    }

    return { predict: predict };
  }

  const NestedEngine = Object.freeze({ create: create });
  root.NestedEngine = NestedEngine;
  if (typeof module !== "undefined" && module && module.exports) {
    module.exports = NestedEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
