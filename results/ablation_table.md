# Ablation Results

> Note: `minirag_only` uses `minirag_inspired_hybrid (bm25+graph+chunk_dense)` (overlapping 1200-char chunks, 200 overlap, mean top-2 chunk cosine sim) — NOT official `HKUDS/MiniRAG` LLM entity extraction. All MaxSim scoring ran uniformly on `cpu` with pre-warmed query caches. `GenEval` ran on a stratified sample of `n=36` ({'multi_hop': 12, 'table_chart': 12, 'text_only': 12}) with `max_context_chars=6000`.

| variant | Recall@1 | R@1_95CI | Recall@5 | R@5_95CI | MRR@10 | NDCG@10 | Text_Score_ms | Visual_Encode_Score_ms | Total_Latency_ms | Skip_Rate_% | Visual_Index_MB | Token_F1 | LLM_Judge_Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minirag_only | 0.4667 | [0.410,0.527] | 0.7300 | [0.677,0.783] | 0.5766 | 0.6235 | 2.6800 | 0.0000 | 2.6800 | 100.0000 | 0.0000 | 0.3132 | 0.2778 |
| modernvbert_only | 0.7233 | [0.670,0.773] | 0.8767 | [0.840,0.910] | 0.7902 | 0.8215 | 0.0000 | 21.9600 | 21.9600 | 0.0000 | 52.8000 | 0.3032 | 0.2500 |
| naive_rrf | 0.5900 | [0.533,0.643] | 0.8667 | [0.830,0.903] | 0.7088 | 0.7598 | 2.9900 | 21.8400 | 24.8400 | 0.0000 | 52.8000 | 0.3197 | 0.2500 |
| plus_visual_graph | 0.5667 | [0.513,0.623] | 0.7700 | [0.720,0.817] | 0.6514 | 0.6850 | 3.0000 | 12.8400 | 15.8300 | 0.0000 | 52.8000 | 0.2976 | 0.2500 |
| plus_adaptive_gate | 0.6400 | [0.587,0.697] | 0.8600 | [0.820,0.897] | 0.7337 | 0.7715 | 3.1300 | 13.2400 | 16.3700 | 3.7000 | 52.8500 | 0.2952 | 0.2500 |
| plus_logreg_gate | 0.6100 | [0.553,0.667] | 0.8167 | [0.773,0.857] | 0.6983 | 0.7356 | 3.3100 | 12.7300 | 16.0300 | 7.0000 | 52.8500 | 0.2989 | 0.2778 |
| full_system_2x | 0.6500 | [0.593,0.703] | 0.8500 | [0.810,0.890] | 0.7344 | 0.7710 | 3.1800 | 13.0200 | 16.2000 | 3.7000 | 26.5000 | 0.2966 | 0.2500 |
| full_system_4x | 0.6333 | [0.577,0.687] | 0.8533 | [0.817,0.890] | 0.7302 | 0.7681 | 3.8800 | 13.0600 | 16.9400 | 3.7000 | 13.3200 | 0.3084 | 0.2500 |

## Breakdown by Query Category

| variant | category | n | Recall@1 | Recall@5 | MRR@10 | NDCG@10 | Total_Latency_ms | Skip_Rate_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minirag_only | multi_hop | 113 | 0.4513 | 0.7434 | 0.5719 | 0.6230 | 2.7300 | 100.0000 |
| minirag_only | table_chart | 147 | 0.4218 | 0.7007 | 0.5404 | 0.5915 | 2.6600 | 100.0000 |
| minirag_only | text_only | 40 | 0.6750 | 0.8000 | 0.7229 | 0.7423 | 2.6200 | 100.0000 |
| modernvbert_only | multi_hop | 113 | 0.7699 | 0.8850 | 0.8187 | 0.8488 | 21.7700 | 0.0000 |
| modernvbert_only | table_chart | 147 | 0.6871 | 0.8571 | 0.7634 | 0.7932 | 21.6900 | 0.0000 |
| modernvbert_only | text_only | 40 | 0.7250 | 0.9250 | 0.8080 | 0.8485 | 23.5200 | 0.0000 |
| naive_rrf | multi_hop | 113 | 0.6106 | 0.8673 | 0.7239 | 0.7795 | 24.6400 | 0.0000 |
| naive_rrf | table_chart | 147 | 0.5578 | 0.8503 | 0.6822 | 0.7309 | 24.5400 | 0.0000 |
| naive_rrf | text_only | 40 | 0.6500 | 0.9250 | 0.7644 | 0.8105 | 26.4800 | 0.0000 |
| plus_visual_graph | multi_hop | 113 | 0.5841 | 0.7788 | 0.6689 | 0.7046 | 15.5900 | 0.0000 |
| plus_visual_graph | table_chart | 147 | 0.5306 | 0.7551 | 0.6190 | 0.6547 | 15.6000 | 0.0000 |
| plus_visual_graph | text_only | 40 | 0.6500 | 0.8000 | 0.7208 | 0.7414 | 17.3700 | 0.0000 |
| plus_adaptive_gate | multi_hop | 113 | 0.6549 | 0.8673 | 0.7515 | 0.7926 | 16.4600 | 0.9000 |
| plus_adaptive_gate | table_chart | 147 | 0.6122 | 0.8639 | 0.7153 | 0.7558 | 16.6500 | 0.7000 |
| plus_adaptive_gate | text_only | 40 | 0.7000 | 0.8250 | 0.7508 | 0.7695 | 15.1100 | 22.5000 |
| plus_logreg_gate | multi_hop | 113 | 0.6195 | 0.8230 | 0.7144 | 0.7540 | 16.7400 | 0.0000 |
| plus_logreg_gate | table_chart | 147 | 0.5782 | 0.8163 | 0.6741 | 0.7158 | 16.4100 | 3.4000 |
| plus_logreg_gate | text_only | 40 | 0.7000 | 0.8000 | 0.7417 | 0.7565 | 12.6400 | 40.0000 |
| full_system_2x | multi_hop | 113 | 0.6549 | 0.8496 | 0.7438 | 0.7825 | 16.2600 | 0.9000 |
| full_system_2x | table_chart | 147 | 0.6327 | 0.8571 | 0.7227 | 0.7625 | 16.5600 | 0.7000 |
| full_system_2x | text_only | 40 | 0.7000 | 0.8250 | 0.7508 | 0.7695 | 14.7500 | 22.5000 |
| full_system_4x | multi_hop | 113 | 0.6372 | 0.8496 | 0.7389 | 0.7791 | 17.1900 | 0.9000 |
| full_system_4x | table_chart | 147 | 0.6122 | 0.8639 | 0.7179 | 0.7593 | 17.1800 | 0.7000 |
| full_system_4x | text_only | 40 | 0.7000 | 0.8250 | 0.7508 | 0.7695 | 15.3700 | 22.5000 |
