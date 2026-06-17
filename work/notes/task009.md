# task009 — value-plane rebuild (STRIDED slice)

Rule: downsample by 3 — slice channels 1..9, rows/cols 0,3,6,..,27 (steps=[1,3,3]) -> (1,9,10,10).
Old: strided `Slice(input)` f32 = input-coupling floor, fed to Cast.
Rebuild: STRIDED eye matrices eyeH[k,3k]=1 / eyeW[k,3k]=1 collapse the strided rows/cols;
palette [1..9] (c0=1 so no occupancy fix needed). Einsum value-plane + Equal -> u8 onehot.
This is why valueplane.py (gen-1) failed on t9: it assumed a contiguous eye; valueplane2.py
reads the Slice steps input and builds the strided eye.  35051 -> 34362  (+0.020).
