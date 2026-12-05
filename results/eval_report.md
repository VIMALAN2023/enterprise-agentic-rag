# Evaluation report

Run on 2026-12-05 · 25 questions · models: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-flash-lite-latest, gemini-3.5-flash

| Metric | Score |
|---|---|
| Retrieval recall | 100% |
| Context precision | 100% |
| Answer accuracy (LLM judge) | 100% |
| Citation accuracy | 100% |
| False refusal rate | 0% |
| Out-of-scope refusal accuracy | 100% |
| Latency p50 / p95 | 11721 ms / 23976 ms |

## Per question

| ID | Status | Correct | Cited | Attempts | Latency |
|---|---|---|---|---|---|
| leave-01 | answered | ✅ | hr-leave-policy.md | 1 | 15761 ms |
| leave-02 | answered | ✅ | hr-leave-policy.md | 1 | 14987 ms |
| leave-03 | answered | ✅ | hr-leave-policy.md | 1 | 11828 ms |
| leave-04 | answered | ✅ | hr-leave-policy.md | 1 | 10466 ms |
| travel-01 | answered | ✅ | travel-expense-policy.md | 1 | 16348 ms |
| travel-02 | answered | ✅ | travel-expense-policy.md | 1 | 11074 ms |
| travel-03 | answered | ✅ | travel-expense-policy.md | 1 | 10149 ms |
| travel-04 | answered | ✅ | travel-expense-policy.md | 1 | 10242 ms |
| proc-01 | answered | ✅ | procurement-policy.md | 1 | 10986 ms |
| proc-02 | answered | ✅ | procurement-policy.md | 1 | 13137 ms |
| sec-01 | answered | ✅ | it-security-policy.md | 1 | 11455 ms |
| sec-02 | answered | ✅ | it-security-policy.md | 1 | 11144 ms |
| it-01 | answered | ✅ | it-helpdesk-faq.md | 1 | 11007 ms |
| remote-01 | answered | ✅ | remote-work-policy.md | 1 | 11863 ms |
| remote-02 | answered | ✅ | remote-work-policy.md | 1 | 11721 ms |
| ml-fr-01 | answered | ✅ | remote-work-policy.md | 1 | 10717 ms |
| ml-es-01 | answered | ✅ | travel-expense-policy.md | 1 | 10788 ms |
| ml-hi-01 | answered | ✅ | hr-leave-policy.md | 1 | 12128 ms |
| ml-ta-01 | answered | ✅ | it-security-policy.md | 1 | 17573 ms |
| ml-de-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 11055 ms |
| xl-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 11553 ms |
| oos-01 | no_answer | ✅ refused | – | 2 | 16600 ms |
| oos-02 | no_answer | ✅ refused | – | 2 | 23976 ms |
| oos-03 | no_answer | ✅ refused | – | 2 | 15219 ms |
| oos-04 | no_answer | ✅ refused | – | 2 | 25038 ms |
