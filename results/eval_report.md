# Evaluation report

Run on 2026-11-29 · 25 questions · models: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-flash-lite-latest, gemini-3.5-flash

| Metric | Score |
|---|---|
| Retrieval recall | 100% |
| Context precision | 100% |
| Answer accuracy (LLM judge) | 100% |
| Citation accuracy | 100% |
| False refusal rate | 0% |
| Out-of-scope refusal accuracy | 100% |
| Latency p50 / p95 | 8151 ms / 27533 ms |

## Per question

| ID | Status | Correct | Cited | Attempts | Latency |
|---|---|---|---|---|---|
| leave-01 | answered | ✅ | hr-leave-policy.md | 1 | 27533 ms |
| leave-02 | answered | ✅ | hr-leave-policy.md | 1 | 5267 ms |
| leave-03 | answered | ✅ | hr-leave-policy.md | 1 | 4946 ms |
| leave-04 | answered | ✅ | hr-leave-policy.md | 1 | 5482 ms |
| travel-01 | answered | ✅ | travel-expense-policy.md | 1 | 5036 ms |
| travel-02 | answered | ✅ | travel-expense-policy.md | 1 | 6084 ms |
| travel-03 | answered | ✅ | travel-expense-policy.md | 1 | 19036 ms |
| travel-04 | answered | ✅ | travel-expense-policy.md | 1 | 8645 ms |
| proc-01 | answered | ✅ | procurement-policy.md | 1 | 10660 ms |
| proc-02 | answered | ✅ | procurement-policy.md | 1 | 5349 ms |
| sec-01 | answered | ✅ | it-security-policy.md | 1 | 15752 ms |
| sec-02 | answered | ✅ | it-security-policy.md | 1 | 12016 ms |
| it-01 | answered | ✅ | it-helpdesk-faq.md | 1 | 8151 ms |
| remote-01 | answered | ✅ | remote-work-policy.md | 1 | 4430 ms |
| remote-02 | answered | ✅ | remote-work-policy.md | 1 | 5417 ms |
| ml-fr-01 | answered | ✅ | remote-work-policy.md | 1 | 6059 ms |
| ml-es-01 | answered | ✅ | travel-expense-policy.md | 1 | 29976 ms |
| ml-hi-01 | answered | ✅ | hr-leave-policy.md | 1 | 8286 ms |
| ml-ta-01 | answered | ✅ | it-security-policy.md | 1 | 5069 ms |
| ml-de-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 7825 ms |
| xl-01 | answered | ✅ | dienstwagen-richtlinie.md | 1 | 15032 ms |
| oos-01 | no_answer | ✅ refused | – | 2 | 14089 ms |
| oos-02 | no_answer | ✅ refused | – | 2 | 11004 ms |
| oos-03 | no_answer | ✅ refused | – | 2 | 7503 ms |
| oos-04 | no_answer | ✅ refused | – | 2 | 10714 ms |
