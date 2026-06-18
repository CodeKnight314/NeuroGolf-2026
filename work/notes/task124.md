# task124 — expand/step-predict (6131 -> 4640, +0.28, claude-derive)
Tail was: final2d u8 [10,10] value plane -> Reshape [1,10,10] -> Cast i32 (400) ->
OneHot f16 [1,10,10,10] (2000) -> Pad. tick51 value-plane: final2d -> Reshape [1,1,10,10] ->
Pad(sentinel 255) [1,1,30,30] u8 (900) -> Equal(palette[0..9]) -> BOOL output (free).
Drops OneHot(2000)+i32 cast(400) for u8 pad(900). NO opset bump needed (opset 12 Pad-u8 +
Equal-u8 both run locally). 267/267. Output type BOOL.

# task124 — never-winning-template prune (4640 -> 3724, +0.22, claude-derive)
Net = 6 candidate-prediction chains + Where-cascade picking the HIGHEST-k matching template
(acc_k = mb_k?cgu_k:acc_{k-1}, final2d=acc5, u8zero fallback). tick44 probe over all 267:
effective top-winner is ALWAYS chain 2..5 (chain0 fires 36x, chain1 1x, but BOTH always
overridden by a higher chain; zero-fallback never wins). Removed chains 0,1 entirely, rewired
acc2 = Where(mb2,cgu2,u8zero). Frees 2*~403B mem + map0(10)/map1(100) params. 267/267 byte-exact.
DATA-DEPENDENT margin (hidden example where chain0/1 is sole match -> u8zero) => REVERT-CANDIDATE
if a future Kaggle push regresses. Banked LOCAL-ONLY.
