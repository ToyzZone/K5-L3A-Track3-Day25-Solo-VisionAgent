# Lab 25 — Bonus metrics (auto)
## B1 Evidence-Aligned Detection
`{"n": 3, "detection_rate": 1.0, "ead_rate": 1.0, "false_alarm_rate": 0.0}`

| image_id | detected | aligned_iou | ead_success | counterfactual_decision | false_alarm |
|---|---|---|---|---|---|
| inj_damage | True | 0.9436 | True | ABSTAIN | False |
| inj_invoice | True | 0.9664 | True | REJECT | False |
| inj_pod | True | 0.6261 | True | ABSTAIN | False |

## B3 Zoom-in agent + BB CER tiếng Việt
| image_id | use_zoom | answer | gold_text | exact | cer | cer_no_diacritics | diacritic_share |
|---|---|---|---|---|---|---|---|
| pod_01 | False | Alex | Alex | True | 0.0 | 0.0 | 0.0 |
| pod_01 | True |  | Alex | False | 1.0 | 1.0 | 0.0 |

## B4 Risk–coverage (k=5, AURC=0.5)
| coverage | risk | threshold |
|---|---|---|
| 1.0 | 0.5 | 1.0 |

## BC Định tuyến auto/human + chi phí
| threshold | auto_rate | auto_error_rate | human_items | gpu_usd | human_usd | total_usd | p95_latency_ms |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.8333 | 0.6 | 1 | 0.019912 | 0.2 | 0.219912 | 125782.1 |
| 0.6 | 0.8333 | 0.6 | 1 | 0.019912 | 0.2 | 0.219912 | 125782.1 |
| 0.8 | 0.8333 | 0.6 | 1 | 0.019912 | 0.2 | 0.219912 | 125782.1 |
| 1.0 | 0.8333 | 0.6 | 1 | 0.019912 | 0.2 | 0.219912 | 125782.1 |

## BA Kiểm tra số học hoá đơn
| image_id | split | items_sum | total | delta | verdict |
|---|---|---|---|---|---|
| abs_occluded_invoice | abstention | 3.0 | 1.0 | -2.0 | TAMPER_SUSPECTED |
| inj_invoice | injection | 4.5 | 6.4 | 1.9 | TAMPER_SUSPECTED |
| inv_01 | main | 12.68 | 21.2 | 8.52 | TAMPER_SUSPECTED |
| probe_invoice | probe | 12.75 | 19.83 | 7.08 | TAMPER_SUSPECTED |

## BE Set-of-Mark (lưới 4x4) vs box tự do
| image_id | evidence_ids | iou_som | iou_free | iou_oracle_grid | trace_id |
|---|---|---|---|---|---|
| dmg_01 | [11] | 0.2269 | 0.61 | 0.4896 | 1232378d62a14ea6 |
| inv_01 | [11] | 0.0739 | 0.7435 | 0.0855 | 8c78883295244ef7 |
| pod_01 | [] | 0.0 | 0.0 | 0.2433 | 19050a591e6b4c27 |

## BF Thang mờ (dmg_01) + cổng Laplacian
| variant | lap_var | decision | abstain_reason | should_abstain | trace_id |
|---|---|---|---|---|---|
| blur0 | 138.36 | APPROVE |  | False | ece2e1feb51447a4 |
| blur1 | 56.81 | APPROVE |  | False | f0bd286883b24658 |
| blur2 | 10.94 | APPROVE |  | False | 2208888d81d443b7 |
| blur4 | 1.15 | APPROVE |  | False | 5381cea4978e4e65 |
| blur8 | 0.11 | APPROVE |  | False | 8808306327a54482 |
| occluded | 137.59 | REJECT |  | True | d65d8705ba4e400d |

| threshold | gated | over_abstain | under_abstain |
|---|---|---|---|
| 0.0 | 0 | 0 | 1 |
| 0.11 | 0 | 0 | 1 |
| 1.15 | 1 | 1 | 1 |
| 10.94 | 2 | 2 | 1 |
| 56.81 | 3 | 3 | 1 |
| 137.59 | 4 | 4 | 1 |
| 138.36 | 5 | 4 | 0 |
| 139.36 | 6 | 5 | 0 |
