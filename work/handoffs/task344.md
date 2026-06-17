# Handoff — task344

solved: False

## Synthesis
(auto handoff; model unavailable: OpenRouter call failed after 4 retries: Client error '400 Bad Request' for url 'https://openrouter.ai/api/v1/chat/completions'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/400) Best partial fraction 0.237.

## Best partial seen
- arc-gen/agi pass fraction: 0.2368
- best score: {"ready": false, "cost": 900, "points": 18.197605236675688, "params": 900, "memory": 0, "arc_agi": {"right": 1, "wrong": 3}, "arc_gen": {"right": 62, "wrong": 200}, "error": null, "target_cost": 910, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 2, 0, 0, 0, 0, 3, 2, 0], [0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 0], [5, 3, 0, 0, 0, 5, 0, 2, 0]], "expected": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 0, 0, 0, 0, 0, 8, 0, 0], [0, 8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 8, 0], [5, 3, 0, 0, 0, 5, 0, 0, 0]], "predicted": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 0, 0, 0, 0, 0, 8, 0, 0], [0, 8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2, 8], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 8, 0], [5, 3, 0, 0, 0, 5, 0, 0, 0], [10, 0, 10, 10, 10, 10, 10, 8]]}, "diff": "size mismatch: expected 7x9, got 8x9"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=900 err=None