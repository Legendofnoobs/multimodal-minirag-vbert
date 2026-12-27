# Ablation Results

> Note: `minirag_only` uses `minirag_inspired_hybrid (bm25+graph+chunk_dense)` (overlapping 1200-char chunks, 200 overlap, mean top-2 chunk cosine sim) — NOT official `HKUDS/MiniRAG` LLM entity extraction. All MaxSim scoring ran uniformly on `cpu` with pre-warmed query caches. `GenEval` ran on a stratified sample of `n=36` ({'multi_hop': 12, 'table_chart': 12, 'text_only': 12}) with `max_context_chars=6000`.

| variant | Recall@1 | R@1_95CI | Recall@5 | R@5_95CI | MRR@10 | NDCG@10 | Text_Score_ms | Visual_Encode_Score_ms | Total_Latency_ms | Skip_Rate_% | Visual_Index_MB | Token_F1 | LLM_Judge_Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minirag_only | 0.5312 | [0.450,0.606] | 0.8250 | [0.769,0.881] | 0.6601 | 0.7106 | 1.5400 | 0.0000 | 1.5400 | 100.0000 | 0.0000 | 0.4731 | 0.4722 |
| modernvbert_only | 0.6937 | [0.625,0.769] | 0.8938 | [0.844,0.944] | 0.7835 | 0.8214 | 0.0000 | 15.9900 | 15.9900 | 0.0000 | 22.0800 | 0.4446 | 0.4444 |
| naive_rrf | 0.6250 | [0.550,0.700] | 0.8625 | [0.812,0.919] | 0.7347 | 0.7784 | 1.7100 | 16.0600 | 17.7700 | 0.0000 | 22.0800 | 0.4566 | 0.4444 |
| plus_visual_graph | 0.6188 | [0.544,0.688] | 0.8688 | [0.819,0.919] | 0.7287 | 0.7699 | 1.8200 | 13.2400 | 15.0600 | 0.0000 | 22.0800 | 0.4566 | 0.4444 |
| plus_adaptive_gate | 0.6813 | [0.613,0.750] | 0.8688 | [0.812,0.919] | 0.7665 | 0.7982 | 1.8400 | 12.9200 | 14.7600 | 2.5000 | 22.0800 | 0.4572 | 0.4444 |
| plus_logreg_gate | 0.6813 | [0.613,0.750] | 0.8625 | [0.812,0.919] | 0.7662 | 0.7979 | 1.8200 | 12.9200 | 14.7300 | 1.9000 | 22.0800 | 0.4332 | 0.4167 |
| full_system_2x | 0.6750 | [0.606,0.744] | 0.8625 | [0.806,0.913] | 0.7601 | 0.7892 | 1.7400 | 12.7000 | 14.4400 | 2.5000 | 11.0600 | 0.4444 | 0.4444 |
| full_system_4x | 0.6813 | [0.606,0.750] | 0.8750 | [0.825,0.925] | 0.7702 | 0.8013 | 1.7300 | 12.5500 | 14.2800 | 2.5000 | 5.5500 | 0.4781 | 0.4722 |

## Breakdown by Query Category

| variant | category | n | Recall@1 | Recall@5 | MRR@10 | NDCG@10 | Total_Latency_ms | Skip_Rate_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| minirag_only | multi_hop | 70 | 0.4571 | 0.7857 | 0.5979 | 0.6552 | 1.5500 | 100.0000 |
| minirag_only | table_chart | 78 | 0.5513 | 0.8590 | 0.6893 | 0.7414 | 1.5400 | 100.0000 |
| minirag_only | text_only | 12 | 0.8333 | 0.8333 | 0.8333 | 0.8333 | 1.4700 | 100.0000 |
| modernvbert_only | multi_hop | 70 | 0.7429 | 0.9143 | 0.8207 | 0.8575 | 15.4800 | 0.0000 |
| modernvbert_only | table_chart | 78 | 0.6667 | 0.8718 | 0.7596 | 0.7940 | 16.1200 | 0.0000 |
| modernvbert_only | text_only | 12 | 0.5833 | 0.9167 | 0.7215 | 0.7887 | 18.0400 | 0.0000 |
| naive_rrf | multi_hop | 70 | 0.5857 | 0.8286 | 0.7075 | 0.7607 | 17.3200 | 0.0000 |
| naive_rrf | table_chart | 78 | 0.6282 | 0.8974 | 0.7425 | 0.7821 | 17.8500 | 0.0000 |
| naive_rrf | text_only | 12 | 0.8333 | 0.8333 | 0.8426 | 0.8584 | 19.8700 | 0.0000 |
| plus_visual_graph | multi_hop | 70 | 0.5857 | 0.8429 | 0.7010 | 0.7434 | 14.6000 | 0.0000 |
| plus_visual_graph | table_chart | 78 | 0.6154 | 0.8974 | 0.7360 | 0.7799 | 15.1400 | 0.0000 |
| plus_visual_graph | text_only | 12 | 0.8333 | 0.8333 | 0.8426 | 0.8584 | 17.1200 | 0.0000 |
| plus_adaptive_gate | multi_hop | 70 | 0.7000 | 0.8429 | 0.7634 | 0.7899 | 14.6300 | 0.0000 |
| plus_adaptive_gate | table_chart | 78 | 0.6538 | 0.8974 | 0.7641 | 0.8012 | 14.8600 | 2.6000 |
| plus_adaptive_gate | text_only | 12 | 0.7500 | 0.8333 | 0.8000 | 0.8267 | 14.8400 | 16.7000 |
| plus_logreg_gate | multi_hop | 70 | 0.7000 | 0.8286 | 0.7647 | 0.7907 | 14.5900 | 0.0000 |
| plus_logreg_gate | table_chart | 78 | 0.6538 | 0.8974 | 0.7623 | 0.7998 | 15.1200 | 0.0000 |
| plus_logreg_gate | text_only | 12 | 0.7500 | 0.8333 | 0.8009 | 0.8277 | 13.1000 | 25.0000 |
| full_system_2x | multi_hop | 70 | 0.6571 | 0.8429 | 0.7409 | 0.7701 | 14.2900 | 0.0000 |
| full_system_2x | table_chart | 78 | 0.6795 | 0.8846 | 0.7724 | 0.8042 | 14.5600 | 2.6000 |
| full_system_2x | text_only | 12 | 0.7500 | 0.8333 | 0.7917 | 0.8026 | 14.5500 | 16.7000 |
| full_system_4x | multi_hop | 70 | 0.6714 | 0.8571 | 0.7573 | 0.7861 | 14.1200 | 0.0000 |
| full_system_4x | table_chart | 78 | 0.6795 | 0.8974 | 0.7771 | 0.8108 | 14.4100 | 2.6000 |
| full_system_4x | text_only | 12 | 0.7500 | 0.8333 | 0.8009 | 0.8277 | 14.3900 | 16.7000 |
