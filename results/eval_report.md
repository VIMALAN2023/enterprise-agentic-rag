# Evaluation report

Run on 2026-11-28 · 25 questions · models: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-flash-lite-latest, gemini-3.5-flash

| Metric | Score |
|---|---|
| Retrieval recall | 100% |
| Context precision | 100% |
| Answer accuracy (LLM judge) | 95% |
| Citation accuracy | 100% |
| False refusal rate | 0% |
| Out-of-scope refusal accuracy | 100% |
| Latency p50 / p95 | 5317 ms / 18975 ms |

## Per question

| ID | Status | Correct | Cited | Attempts | Latency |
|---|---|---|---|---|---|
| leave-01 | answered | ✅ | hr-leave-policy.md | 1 | 5258 ms |
| leave-02 | answered | ✅ | hr-leave-policy.md | 1 | 4800 ms |
| leave-03 | answered | ✅ | hr-leave-policy.md | 1 | 4397 ms |
| leave-04 | answered | ✅ | hr-leave-policy.md | 1 | 4589 ms |
| travel-01 | answered | ✅ | travel-expense-policy.md | 1 | 5317 ms |
| travel-02 | answered | ✅ | travel-expense-policy.md | 1 | 8565 ms |
| travel-03 | answered | ✅ | travel-expense-policy.md | 1 | 78444 ms |
| travel-04 | answered | ✅ | travel-expense-policy.md | 1 | 5098 ms |
| proc-01 | answered | ✅ | procurement-policy.md | 1 | 4874 ms |
| proc-02 | answered | ✅ | procurement-policy.md | 1 | 5651 ms |
| sec-01 | answered | ✅ | it-security-policy.md | 1 | 4829 ms |
| sec-02 | answered | ✅ | it-security-policy.md | 1 | 4594 ms |
| it-01 | answered | ✅ | it-helpdesk-faq.md | 1 | 4666 ms |
| remote-01 | answered | ✅ | remote-work-policy.md | 1 | 17109 ms |
| remote-02 | answered | ❌ | remote-work-policy.md | 1 | 12340 ms |
| ml-fr-01 | answered | ✅ | remote-work-policy.md | 1 | 4704 ms |
| ml-es-01 | answered | ✅ | travel-expense-policy.md | 1 | 5430 ms |
| ml-hi-01 | answered | ✅ | hr-leave-policy.md | 1 | 4904 ms |
| ml-ta-01 | answered | ✅ | it-security-policy.md | 1 | 12705 ms |
| ml-de-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 18975 ms |
| xl-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 4780 ms |
| oos-01 | no_answer | ✅ refused | – | 2 | 6608 ms |
| oos-02 | no_answer | ✅ refused | – | 2 | 8115 ms |
| oos-03 | no_answer | ✅ refused | – | 2 | 7083 ms |
| oos-04 | no_answer | ✅ refused | – | 2 | 17415 ms |
