# Solution Cookbook

Auto-generated rule + cheap-construction trick for 400 canonical solutions. Grouped by transform family; within a family, cheapest solutions first (study those constructions to golf siblings).

## downsample_or_crop  (96 tasks)
- **task326** (cost 160) — Input tiles a small pattern across the whole grid; output is the top-left minimal tile (2x2).  
  _trick:_ Zero-constant Slice crops top-left 2x2; Pad rounds to output shape. No learned weights needed.  `[Slice,Pad]`
- **task103** (cost 183) — Classify 3x3 pattern by matching against stored templates; output 1x1 grid with the template index as color.  
  _trick:_ Sub+Abs+ReduceSum computes L1 distance from each stored template; Less thresholds the match; Where selects the matched class index.  `[Sub,Abs,ReduceSum,Less,Where]`
- **task056** (cost 213) — Classify a 3x3 binary pattern against stored templates and output the matching template index as a 1x1 grid.  
  _trick:_ Single Conv correlates input against template kernels; ArgMax selects best match; Gather maps match index to output color value.  `[Conv,ArgMax,Gather,Squeeze,Unsqueeze]`
- **task149** (cost 235) — Grid partitioned by lines of 8 into 3x3 panels; output 3x3 with 1 where panel has two or more nonzero cells, else 0.  
  _trick:_ Conv sums nonzero values per panel region; Neg+Concat+Pad assemble the count map; threshold >=2 gives binary output.  `[Conv,Neg,Concat,Pad]`
- **task067** (cost 315) — Input is the same tile repeated N times horizontally; output is one copy of the tile.  
  _trick:_ Conv detects tile period; ReduceSum+Div computes tile width; Greater+Where select first-tile columns; single-pass no loops.  `[Conv,ReduceSum,Div,Greater,Where]`
- **task393** (cost 315) — List the 3 non-zero colors in descending order of pixel count, one per row.  
  _trick:_ ReduceSum counts pixels per color; TopK selects top-3 indices; Equal + Cast maps indices back to color values in one pass.  `[ReduceSum,TopK,Equal,Cast]`
- **task391** (cost 352) — Count occurrences of each non-background color in a grid of 2x2 tiles; output the top-3 rarest colors as a 3x1 column sorted ascending by count.  
  _trick:_ ReduceSum counts tiles per color; TopK selects the 3 smallest; Equal maps indices back to color values; Pad shapes to output.  `[ReduceSum,TopK,Equal,Cast,Pad]`
- **task135** (cost 360) — Crop the top-right 3x3 sub-region from a 9x9 input grid.  
  _trick:_ Single Slice extracts rows 0-2, cols 6-8; Pad adds nothing (zero padding to finalize shape). Zero constants needed.  `[Slice,Pad]`
- **task386** (cost 424) — XOR the left half and right half of the grid (split at divider column 3); nonzero in exactly one half becomes color 3, zero in both stays 0.  
  _trick:_ Two Slice ops extract left and right halves; Mul/Sub compute element-wise symmetric difference; Concat/Pad assembles the 3-column output.  `[Slice,Mul,Sub,Concat,Pad]`
- **task144** (cost 430) — Split 9x4 input at the all-4s row; output 4x4 with 3 where both halves are zero, else 0.  
  _trick:_ Two Slices extract top and bottom halves; Cast+Mul checks both-zero condition; Sub+Concat builds final 4x4 result.  `[Slice,Cast,Mul,Sub,Concat]`
- **task334** (cost 572) — 5x5 binary grid → 3x3 output: each output cell is 5 if the corresponding row/column has more nonzero cells than others, else 0.  
  _trick:_ ReduceSum collapses rows/cols; two Greater thresholds decide which rows/cols are 'active'; Where maps active intersections to color 5.  `[ReduceSum,Greater,Where,Slice,Concat]`
- **task236** (cost 643) — Split input at the divider row (color 4), compute per-cell difference between top and bottom halves, output as new grid.  
  _trick:_ Two Slices extract top/bottom; Sub+Abs computes absolute difference; Constant provides zero baseline; result assembled with Concat, no learned weights needed.  `[Slice,Sub,Abs,Constant,Concat]`
- **task006** (cost 647) — Split 3x7 grid at the color-5 column; output cell=2 where left and right halves both equal 1.  
  _trick:_ Two Slices extract left/right panels; Cast to bool; And finds matching-1 positions; Conv maps result to output color 2.  `[Slice,Cast,And,Not,Conv]`
- **task347** (cost 647) — Merge two side-by-side same-shape panels by OR-ing their nonzero masks; output single panel with color 6 where either panel had nonzero.  
  _trick:_ Slice splits left/right halves; Cast to bool; Or combines masks; Conv+Pad recolors combined mask to 6.  `[Slice,Cast,Or,Conv,Pad]`
- **task026** (cost 724) — Grid split by vertical color-1 line; for each row compare 9-count on left vs right half; output 8 where asymmetric.  
  _trick:_ Slice separates left/right halves; Sub+Mul computes signed difference of 9-counts per row; Cast maps nonzero diff to color-8 in output.  `[Slice,Sub,Mul,Sum,Pad]`
- **task111** (cost 797) — Locate the shape adjacent to the special marker cell (5) and extract its tight bounding box as a small output grid.  
  _trick:_ ReduceSum+ArgMax find row/col centroid of the marked shape; Add+Sub compute bounding-box corners; Slice crops the region; Concat assembles output.  `[ReduceSum,ArgMax,Add,Slice,Concat]`
- **task257** (cost 1077) — Grid divided by cross of 1s into four quadrants; rank quadrants by nonzero count; output 4x4 with quadrants sorted by rank.  
  _trick:_ Four Slice ops extract quadrants; Sub/Mul compute per-quadrant pixel sums as rank scores; Mul selects ranked quadrant and Concat assembles output.  `[Slice,Sub,Mul,Concat,Cast]`
- **task227** (cost 1139) — Output half-height grid: cells where top half (color 3) and bottom half (color 1) differ are set to 2, else 0.  
  _trick:_ Two Slices split top/bottom halves; Cast+Or to booleans; Not+Cast to detect XOR; single Conv aggregates into output cell; recolor to 2 via convolution weights.  `[Slice,Cast,Or,Not,Conv]`
- **task399** (cost 1184) — Detect which of the nine 2x2 block positions in a 5x5 grid are occupied; output a 3x3 indicator.  
  _trick:_ Conv with a 2x2 all-ones kernel detects block presence; ArgMax finds occupied location; Gather places a 1 in the 3x3 output position.  `[Conv,ArgMax,Gather,ReduceSum,Abs]`
- **task235** (cost 1230) — Identify which digit-shape each of three column-separated 4xN panels encodes, output one row per panel filled with its digit's color.  
  _trick:_ Three parallel Slice+MatMul+ArgMax pipelines classify each panel via dot-product matching against stored templates; OneHot+Expand fills output rows.  `[Slice,MatMul,ArgMax,OneHot,Expand]`
- **task072** (cost 1309) — Split grid at the row of 4s; XOR-combine top and bottom halves, recoloring 2s to 3s where combined nonzero.  
  _trick:_ Two Slice ops extract top/bottom halves; Abs+Sub computes symmetric difference; Pad assembles 6-row output with color mapping via Sub/Cast.  `[Slice,Sub,Abs,Pad,Cast]`
- **task180** (cost 1388) — Split 8x8 grid into four 4x4 quadrants and OR-merge them into a single 4x4 output.  
  _trick:_ Four Slice ops extract quadrants; Sub+Mul chains compute pairwise OR (nonzero wins); Concat assembles the merged result; no conditionals needed.  `[Slice,Sub,Mul,Concat,Pad]`
- **task207** (cost 1875) — 5x5 grid with a blank middle row/column; collapse to 2x2 by summing each quadrant and taking the dominant nonzero value.  
  _trick:_ Slice extracts four quadrants; Cast+Sum aggregates; ReduceSum per quadrant feeds ArgMax to pick dominant color; Gather+Concat assembles 2x2 output.  `[Slice,ReduceSum,ArgMax,Gather,Concat]`
- **task038** (cost 2174) — Count how many complete 2x2 blocks of color 1 exist versus color 2; output a 1x5 binary vector encoding the comparison result.  
  _trick:_ Four Slice offsets check all 2x2 alignments; Mul reduces to complete-block mask; ReduceSum tallies blocks; Sub+Relu encodes which color wins per position.  `[Slice,Mul,ReduceSum,Relu,Sub]`
- **task296** (cost 2947) — Merge left and right halves of a symmetric 5xW grid by OR-max into a single 3x3 pattern, dropping empty center column.  
  _trick:_ Six Slices carve left/right quadrants; Max collapses symmetric halves; ReduceMax + Sub strips border, Pad fixes shape.  `[Slice,Max,ReduceMax,Sub,Concat]`
- **task100** (cost 3538) — Output 2x2 grid filled with color of the larger rectangle (by interior area).  
  _trick:_ ReduceMax computes each rect's span; ArgMax picks larger rect index; Equal+Cast+Mul selects its color; ReduceSum confirms area.  `[ReduceMax,ArgMax,Equal,Cast,Mul]`
- **task316** (cost 3902) — Collect scattered nonzero values from a 10x10 sparse grid and sort them into a 3x3 output by descending row then ascending column position.  
  _trick:_ Nine Equal+And+ReduceSum chains count each color's pixels; Conv detects nonzero positions; ArgMax pairs extract sorted coordinates; Concat assembles the 3x3 result.  `[Equal,And,ReduceSum,ArgMax,Conv]`
- **task130** (cost 4144) — Downsample 9x9 grid of 3x3 tiles to 3x3: each cell gets the dominant non-5 color in its tile, or 0 if no dominant color.  
  _trick:_ AveragePool identifies dominant tiles; ArgMax selects color; Equal+Cast masks out the noise color 5.  `[Slice,AveragePool,ArgMax,Equal,Cast]`
- **task291** (cost 4327) — Select the single colored rectangle with the largest area (width x height) from among several scattered rectangles.  
  _trick:_ ArgMax on row/col ReduceMax finds bounding extents per color; Mul computes area; ArgMax on areas picks winner; Equal+Where isolates its color value.  `[ArgMax,ReduceMax,Mul,Equal,Where]`
- **task394** (cost 4753) — Find the rectangular region whose border matches a tiled checkerboard, crop and output it.  
  _trick:_ ArgMax + Mod locate period and offset of repeating 2-color pattern; Clip+Gather crop the matching sub-grid; Pad fills remainder.  `[ArgMax,Mod,Gather,Clip,Pad]`
- **task048** (cost 5349) — Output a 1x1 grid with the color of the dominant non-background connected blob in the input.  
  _trick:_ ArgMax+OneHot identifies dominant color class; 12 Conv kernels act as per-color presence detectors; Gather maps detected class to output color value.  `[ArgMax,OneHot,Conv,Greater,Gather]`
- **task247** (cost 6168) — Find all distinct colored shapes (by color); output a grid of height=max_shape_height, one column per color, filled with that color.  
  _trick:_ ReduceSum+Less finds bounding height per color; ArgMax locates each color's column; Transpose reorients; Where selects fill region.  `[ReduceSum,ArgMax,Transpose,Less,Where]`
- **task259** (cost 6425) — Crop the non-background colored rectangle out of a grid filled with 1s, replacing background color with 0.  
  _trick:_ Two Conv ops detect non-1 region extent; ArgMax finds bounding box edges; Gather+Sub extracts crop bounds; Less masks background to 0.  `[Conv,ArgMax,Gather,Sub,Less]`
- **task121** (cost 6530) — Select the shape whose bounding-box pattern matches the shape with the most unique cell arrangement.  
  _trick:_ ReduceSum+ArgMax locate each blob; OneHot+Mul extract one shape's pattern; Gather assembles it into the output.  `[ReduceSum,ArgMax,OneHot,Gather,Mul]`
- **task263** (cost 7233) — Given N stacked 3x3 patterns, select the one with the most filled (nonzero) cells and output it.  
  _trick:_ Repeated Slice/ReduceSum/Sub chains count filled cells per pattern; Greater/Where comparisons select the maximum-density 3x3 block.  `[Slice,ReduceSum,Sub,Greater,Where]`
- **task039** (cost 7772) — Crop the top-left quadrant of a symmetric concentric-ring pattern centered in the grid.  
  _trick:_ ReduceSum+Greater finds first nonzero row/col; ArgMax picks center; Gather extracts quadrant bounds; output is top-left quarter of the pattern.  `[ReduceSum,ArgMax,Gather,Add,Pad]`
- **task372** (cost 7880) — Grid is split by a row of 5s into top and bottom halves; merge halves by OR-ing nonzero cells (superimposing sparse dots from both halves) into one output.  
  _trick:_ Three Slices extract top half, bottom half, and the divider row; Greater detects nonzero; single Where merges; Pad produces output. Ultra-minimal, 9 nodes total.  `[Slice,Greater,Where,Pad,Cast]`
- **task021** (cost 8128) — Grid partitioned by full-span divider lines of one color; output small grid giving the count of sections in each dimension.  
  _trick:_ ReduceSum counts divider rows and cols; ArgMax locates their positions; Equal+And masks section boundaries; Mul produces section-count grid.  `[ReduceSum,ReduceMax,ArgMax,Equal,Mul]`
- **task360** (cost 8426) — Split input at a vertical color-5 divider; mirror the right half onto the left, then output only the merged left half.  
  _trick:_ Four Slice ops isolate left/right halves around divider column; ReduceMax merges; Sub+Mul normalize; Pad finalizes half-width output.  `[Slice,ReduceMax,Sub,Mul,Pad]`
- **task049** (cost 8704) — Crop and return the bounding box of the innermost non-zero colored sub-region.  
  _trick:_ ReduceSum collapses axes to find nonzero spans; ArgMax/ArgMin locate tight bounding rows/cols; Reshape+Mul extracts the cropped sub-grid.  `[ReduceSum,ArgMax,ArgMin,Gather,Mul]`
- **task346** (cost 9092) — Output the single color value that appears most frequently outside the 3x3 bordered region.  
  _trick:_ AveragePool+ReduceMax locates the bordered region; ReduceSum counts color frequencies outside it; ArgMax selects dominant color; OneHot+Pad formats 1x1 output.  `[AveragePool,ReduceSum,ArgMax,OneHot,Pad]`
- **task057** (cost 9656) — Crop bounding box of nonzero shape, then concatenate it with its left-right mirror horizontally.  
  _trick:_ Two ReduceSum+ArgMax pairs find row/col bounding box; two Gather ops extract and mirror the crop; Add combines indices.  `[ReduceSum,ArgMax,Gather,Add,Pad]`
- **task188** (cost 10664) — Input is horizontally duplicated; output is the single unique half (left or right copy).  
  _trick:_ ReduceMax+Div split candidate halves; Slice+Sub+Abs+ReduceSum measures difference between halves to pick the non-duplicated crop.  `[Slice,ReduceSum,Sub,Abs,Where]`
- **task400** (cost 10987) — Decode a 24x24 grid whose first two rows encode a 5x5 pattern; reconstruct and output that pattern.  
  _trick:_ Slice extracts first two rows; two ArgMax calls find dominant color and its column offset; Gather with precomputed index tables reconstructs the 5x5 output.  `[Slice,ArgMax,Gather,ReduceMax,Reshape]`
- **task351** (cost 11128) — Extract the 5x5 center quadrant of a 4-quadrant symmetric 16x16 grid, removing the outer symmetric border.  
  _trick:_ ArgMax on each axis finds the bounding box of the inner region; two Gather ops crop it; Pad frames result.  `[ArgMax,ReduceMax,Gather,Slice,Pad]`
- **task290** (cost 11708) — Crop and extract the small colored rectangle from a large canvas, then invert its layer order (border color becomes fill, fill becomes border).  
  _trick:_ Conv detects rectangle boundary; ArgMax finds bounding box; Gather+Slice crops region; Equal+Where swaps inner and outer colors.  `[Conv,ArgMax,Gather,Slice,Where]`
- **task355** (cost 11795) — Output a 1x1 grid whose value is the number of distinct colored regions (quadrants) in the input.  
  _trick:_ ArgMax locates region boundaries; MatMulInteger counts outlier pixels per region; Where selects the answer scalar; Pad wraps to 1x1.  `[ArgMax,MatMulInteger,Where,ReduceMax,Pad]`
- **task184** (cost 12094) — Large grid has 2-3 horizontal color bands; output 2xN encodes dominant color per band and per-band row count.  
  _trick:_ MatMul projects band masks onto color axis after Slice+Sub+Greater locate band boundaries; Equal+Cast selects dominant color per band.  `[ReduceSum,Slice,Greater,MatMul,Equal]`
- **task134** (cost 12380) — Detect a sparse dot pattern distributed across a large grid and decode it into a small 3x3 binary image of the non-background color.  
  _trick:_ ArgMax finds bounding corners of dot cluster; MaxPool pools dot positions into 3x3 bins; Gather maps bins to output pixels.  `[ArgMax,Slice,MaxPool,Gather,Where]`
- **task109** (cost 12397) — Grid split by a full-row/column line into quadrants; replicate and reflect the occupied quadrant into all four quadrants, recoloring to the line color.  
  _trick:_ ReduceSum+ArgMax locate the dividing line axis; MatMul constructs the 4-quadrant symmetric layout; Gather+Reshape pick correct orientation.  `[ReduceSum,ArgMax,MatMul,Gather,Reshape]`
- **task195** (cost 13322) — Locate color-5 segment positions in a 1D band; generate 9x9 output as outer-product pattern of segment mask with itself.  
  _trick:_ ArgMax finds segment start; MatMul of two reshaped 9-vectors computes outer product placing 5s at all (i,j) pairs matching segment positions.  `[ArgMax,Reshape,MatMul,Gather,Add]`
- **task178** (cost 13656) — Collapse the constant axis: if all rows identical output one row; if all cols identical output one column.  
  _trick:_ CumSum+MatMul detects which axis is constant (all rows or all cols same); Equal+Mul extracts the unique slice; result is 1xN or Nx1 with no branching Where.  `[CumSum,MatMul,Equal,ReduceSum,Slice]`
- **task185** (cost 13684) — Detect the stripe period and color of a large repeating-stripe grid; output 3x3 encodes period and color positions.  
  _trick:_ ArgMax on ReduceMax finds stripe axis and offset; Conv detects period length; Div+Cast maps offset to 3x3 output position.  `[ArgMax,ReduceMax,Conv,Div,Concat]`
- **task300** (cost 14751) — Among multiple colored objects in the input, extract the largest (most cells) object's bounding box as the output grid.  
  _trick:_ ReduceSum counts cells per color; ArgMax picks largest; Clip+Gather computes tight bounding box corners; second ArgMax/Gather crops the region.  `[ReduceSum,ArgMax,Gather,Clip,Cast]`
- **task218** (cost 16484) — Colored horizontal bars of varying lengths encode values; output is a small matrix of color and count derived from bar lengths.  
  _trick:_ Conv detects bar segments per color; GatherND picks bar endpoints; OneHot encodes color identity; Mul+Concat assemble output cells.  `[Conv,GatherND,OneHot,ArgMax,CumSum]`
- **task022** (cost 17314) — Multiple small colored objects scattered in large grid; pack each object's bounding-box rows into a compact 3x3 output.  
  _trick:_ Conv detects object extents; MatMul assigns each object to output slot; Reshape+Transpose reorders rows; ReduceSum+Sub normalizes positions.  `[Conv,MatMul,Reshape,Transpose,ReduceSum]`
- **task242** (cost 18285) — Locate the 3x3 zero-hole in a symmetrically-tiled 16x16 grid and extract the tile content at that position.  
  _trick:_ Conv detects the zero-patch; ArgMax finds its row/col; two Gather ops extract the corresponding 3x3 tile from the input.  `[Conv,ArgMax,Gather,Pad]`
- **task031** (cost 18616) — Crop the tight bounding box around the single nonzero-colored shape centered in a mostly-zero grid.  
  _trick:_ ReduceSum along axes + ArgMax/ArgMin finds first/last nonzero row and col; Gather extracts slice bounds; single Pad for output sizing.  `[ReduceSum,ArgMax,Gather,Where,Pad]`
- **task213** (cost 20091) — Each horizontal stripe of the input maps to one output row; output row is uniform color equal to the stripe's dominant color.  
  _trick:_ MatMul scores each stripe against color indicator vectors; ReduceSum aggregates; Less/Where select dominant color per stripe.  `[MatMul,ReduceSum,Reshape,Less,Where]`
- **task079** (cost 21383) — Among multiple small patterns in the grid, output the one that appears most frequently (plurality vote).  
  _trick:_ Conv detects all pattern instances; ReduceSum counts occurrences per pattern type; ArgMax selects most frequent; Gather retrieves the winning pattern's values.  `[Conv,ReduceSum,ArgMax,Gather,Squeeze]`
- **task308** (cost 21799) — Detect all distinct colored cross/bracket patterns scattered on background; collapse their bounding boxes into one compact output grid.  
  _trick:_ ReduceMin/ReduceMax find per-pattern bounding box edges; Equal+And+Or identify pattern corners; Where composites extracted patterns into output.  `[ReduceMin,ReduceMax,Equal,And,Where]`
- **task014** (cost 24124) — Crop the tightest bounding box around nonzero cells and recolor all nonzero values to a new single color.  
  _trick:_ ArgMax/ArgMin on row/col sums find bounding box edges; Gather+Slice crop the region; Where recolors to output color.  `[ArgMax,ArgMin,Gather,Slice,Where]`
- **task183** (cost 24868) — Four corner colors fill a grid where each quadrant's 8-pattern maps corner color to output positions.  
  _trick:_ 12 Gather ops index corner values; Mul+Where masks each quadrant's 8-pattern; Sum folds four corner contributions into output.  `[Gather,Mul,Where,ReduceSum,Sum]`
- **task310** (cost 25739) — Extract the unique color sequence from the repeating row; build a 7x7 bordered matrix with sequence as interior row/col labels and pairwise maxima in interior cells.  
  _trick:_ ArgMax chain extracts sequence positions; pairwise ReduceMax/ArgMax fill interior; Pad adds border; many Reshape/Cast bridge shapes.  `[ArgMax,ReduceMax,Where,Pad,Gather]`
- **task365** (cost 26278) — Locate the rectangular object with the most non-background 5-cells (2 colors); output is that object's bounding box cropped out.  
  _trick:_ CumSum-based row/col bounding-box finder (21x CumSum + Equal masks) replaces explicit argmin/argmax; MatMul crops the region. No Gather LUT.  `[CumSum,Equal,Mul,MatMul,ReduceSum]`
- **task036** (cost 26501) — Count isolated same-color scatter-points in a 30x30 grid, then output a small grid encoding a digit/shape based on that count.  
  _trick:_ ReduceMax scans for point positions; Gather+Reshape maps counts to a learned output shape; large init LUT (1077 elems) stores count-to-shape mapping.  `[ReduceMax,Gather,Reshape,ArgMin,Concat]`
- **task065** (cost 28032) — Grid divided into NxN sections by a line color; output one cell per section showing its non-divider content value.  
  _trick:_ ReduceMax finds divider color; Gather extracts one representative value per section; Reshape collapses sections into output grid.  `[ReduceMax,Gather,Reshape,Where,Cast]`
- **task271** (cost 28991) — 9x9 input divided into nine 3x3 sub-blocks; output 3x3 shows the minority (non-8) color from each sub-block.  
  _trick:_ Conv detects minority-color positions in each 3x3 sub-block; ArgMax selects the dominant minority pixel; Gather maps to output cell.  `[Conv,ArgMax,Gather,Where,Sum]`
- **task177** (cost 29245) — Crop the bounding box of the non-zero rectangular object floating on a zero background.  
  _trick:_ ReduceMax per row/col finds occupied extents; ArgMax pinpoints first/last nonzero row and col; Gather extracts the subgrid; Clip guards edge cases.  `[ReduceMax,ArgMax,Gather,Clip,Slice]`
- **task046** (cost 31506) — Columns of 5s act as separators; non-5 content from both sides is composited into a smaller output grid.  
  _trick:_ Conv detects 5-column positions; MatMul+Abs+Less compute offsets; multiple Pad+Slice+Where layers composite left/right non-5 regions into output.  `[Conv,MatMul,Slice,Where,Gather]`
- **task244** (cost 31782) — Decode a 19x19 grid divided into 4x4 blocks by separator lines; count nonzero cells per block and produce a 4x4 output encoding block occupancy.  
  _trick:_ Gather chains index into block-stripe positions; ReduceSum counts cells per block; Equal+And classify each block; Sum+Pad assembles the 4x4 result.  `[Gather,ReduceSum,Equal,And,Pad]`
- **task174** (cost 32868) — Find the most compact (nearest-square bounding box) colored blob and crop it out as output.  
  _trick:_ ReduceMax+ReduceMin compute each blob's bounding-box extents; MatMul+Transpose scores compactness; ArgMax selects winning blob; arithmetic Slice extracts its crop.  `[ReduceMax,ReduceMin,MatMul,ArgMax,Slice]`
- **task319** (cost 33508) — Detect the tiling period of the large uniform grid and summarize the unique tile as a small NxM output, recoloring with a new color marker for the border.  
  _trick:_ OneHot+Conv detect periodicities; ArgMax+LessOrEqual find tile boundaries; ConvTranspose reconstructs; multiple ReduceMax/ArgMax chain extracts the canonical tile.  `[Conv,ConvTranspose,OneHot,ArgMax,ReduceMax]`
- **task377** (cost 33600) — Find the bounding box of a non-background pattern inside a large uniform grid; output a small canonical frame showing background border with pattern interior.  
  _trick:_ ArgMax+Gather finds nonzero extent along each axis; Sub computes box dimensions; Less+And masks region; Conv detects pattern; Reshape+Concat builds output frame.  `[ArgMax,Gather,Sub,Less,Conv]`
- **task091** (cost 41335) — Crop the grid to the bounding box defined by the straight-line segment (color 5) endpoints, retaining interior scatter.  
  _trick:_ ReduceMin/ReduceMax on nonzero coords compute tight bounding box; Less+Where select crop extent; Gather extracts rows/cols by computed indices.  `[ReduceMax,ReduceMin,Less,Where,Gather]`
- **task384** (cost 43731) — Locate the nonzero shape's bounding box via ArgMax on row/column maxima, then scale each cell 2x to produce an upsampled output cropped to bounding box.  
  _trick:_ Two ArgMax calls on row and column ReduceMax find top-left corner; Gather extracts the cropped region; arithmetic on indices computes output dims; no Tile needed.  `[ReduceMax,ArgMax,Gather,Add,Slice]`
- **task138** (cost 47895) — Rotate or reflect the interior region of a grid delimited by two solid colored cross-lines (rows/cols), preserving the border lines.  
  _trick:_ Conv detects border lines; CumSum+Equal locates interior bounds; Gather reindexes rows and cols to flip interior; Where restores borders.  `[Conv,CumSum,Gather,Equal,Where]`
- **task253** (cost 48269) — Extract four colored L-shaped triominoes from a 13x13 grid and arrange them into a 4x4 mosaic at the corners.  
  _trick:_ Six Gather ops index corner positions; four Where ops place each triomino color; Conv detects bounding boxes; Sum accumulates layers into final 4x4.  `[Gather,Where,Conv,ReduceMax,Sum]`
- **task153** (cost 58873) — Normalize each of the two colored objects' bounding boxes to 3x3 and overlay both shapes in the output, one color per object.  
  _trick:_ ReduceMax+ReduceMin+ArgMax computes bounding boxes; Reshape+Gather resamples each object to 3x3; Add+Where blends two normalized masks.  `[ReduceMax,ReduceMin,ArgMax,Gather,Reshape]`
- **task170** (cost 61055) — Summarize a large structured grid (27xW) encoding colored regions into a 3x3 label map.  
  _trick:_ ArgMax locates region peaks per axis; Concat+Slice+Mul arithmetic assembles 9-cell output; Where+And resolves per-cell color assignments without any LUT.  `[ArgMax,Conv,Where,Concat,Slice]`
- **task029** (cost 61962) — Detect and extract the bounding box of an outlined rectangle in a noisy grid, then crop and return its interior contents.  
  _trick:_ ArgMax/ArgMin on row/col ReduceSum locates rectangle edges; MatMul extracts interior crop; many Cast+Sub+Add ops compute bounding indices.  `[ReduceSum,ArgMax,MatMul,Gather,Reshape]`
- **task088** (cost 63906) — Crop to the bounding box of the non-zero, non-marker region, replacing color 2 with the marker color.  
  _trick:_ ArgMax+ReduceMax locate bounding box corners of the colored region; Gather+Slice extract the crop; Mul+Sub/Add arithmetic computes offsets without loops.  `[ArgMax,ReduceMax,Slice,Gather,Concat]`
- **task238** (cost 64352) — Locate a framed rectangle and a separate colored shape; overlay the shape inside the frame, compositing both into a compact bounding box.  
  _trick:_ ArgMax on ReduceMax locates the frame and shape bounding boxes; Gather maps each object's pixels into a shared output; Where composites with 29 Where ops for multi-color merging.  `[ArgMax,ReduceMax,Gather,Where,Mul]`
- **task264** (cost 79212) — Arrange scattered 3x3 colored-corner patterns (each on a 5-background) into a symmetric 9x9 grid by position.  
  _trick:_ Two Conv ops detect pattern locations; Equal/Mul/ReduceSum classify each pattern's non-5 color; Concat assembles positioned patterns into symmetric output.  `[Conv,Equal,Mul,ReduceSum,Concat]`
- **task201** (cost 79310) — Input has two separate colored shapes and a rectangular 4-cornered frame; crop to the bounding box of the frame, merging the two shapes inside it side by side.  
  _trick:_ ArgMax+Gather (x13) locate bounding extents of each shape and the 4-corner frame; Where chains select and stitch content into a new output sized to the frame.  `[ArgMax,Gather,Where,ReduceMax,Pad]`
- **task396** (cost 79975) — Find the enclosed rectangle with the most interior markers; extract it with border recolored to the marker color.  
  _trick:_ Three Conv passes detect horizontal/vertical border edges and interior markers; Where selects the largest rectangle; Gather crops it out.  `[Conv,Where,Greater,Gather,ReduceMax]`
- **task205** (cost 88450) — Large noisy grid reduced to a small output whose rows/cols show two dominant colors alternating, derived from the input's column color frequencies.  
  _trick:_ 25 repeated Conv+ReduceMax+ArgMax+Where chains classify each column's dominant color; final Where+GreaterOrEqual assembles the small alternating output.  `[Conv,ArgMax,ReduceMax,Where,GatherElements]`
- **task159** (cost 89321) — Ignore input content; output a fixed small pattern (border of 2s, interior of 8s/0s/1s) whose size is determined by input dimensions.  
  _trick:_ ArgMax on precomputed 4105-element LUT maps input (H,W) to a pattern index; four Gather+Where ops assemble the border-framed output pattern from stored templates.  `[ArgMax,Gather,Pad,Where,Sum]`
- **task216** (cost 92713) — Extract a small colored object from a large sparse grid; output is a solid-1 background with color-2 dots at specific relative positions.  
  _trick:_ ArgMax+CumSum locate bounding box of the object; Gather extracts pixel values; And/Not build row-col inclusion masks for crop.  `[ArgMax,CumSum,Gather,And,Mul]`
- **task209** (cost 122356) — Two color-4 corner markers define a frame; fill interior with color blocks derived from shapes in the surrounding input region.  
  _trick:_ ReduceMin/ReduceMax+Sub locate frame corners; Gather samples shape colors at relative positions; Conv detects shape outlines; Div+Mul maps coordinates to block indices.  `[ReduceMin,ReduceMax,Gather,Conv,Where]`
- **task366** (cost 800140) — Grid split by color into two halves; locate a marked pattern in one half and stamp it (recolored) at matching positions in the other half, output the marked half.  
  _trick:_ MaxPool dilates shape detections; ScatterND writes detected pattern positions; ArgMax+Gather pick best-matching color for each stamp; Where selects final values.  `[MaxPool,Where,ScatterND,ArgMax,Conv]`
- **task233** (cost 1467171) — Extract a rectangular object from a large sparse grid, crop its bounding box, and annotate interior cells with new colors based on local neighborhood structure.  
  _trick:_ MaxPool+Where segments object pixels; ScatterND+Gather map bounding-box coords; per-cell Equal/And/Or chains classify each interior position into one of several color codes.  `[MaxPool,Where,ScatterND,Gather,Equal]`
- **task096** (cost ?) — Extract a shape embedded in noise, symmetrize it, and produce a fixed 7x7 output with concentric-ring decoration.  
  _trick:_ CumSum-based row/col bounding-box detection; GatherElements crops the embedded shape; ScatterND places it; concentric rings built via arithmetic distance layers.  `[CumSum,GatherElements,ScatterND,ReduceSum,Mul]`
- **task115** (cost ?) — Extract the three dominant colors and return them sorted by spatial position as a 1x3 or 3x1 row.  
  _trick:_ ReduceSum counts each color region; TopK selects top-3; ArgMax on row/col sums determines spatial order.  `[ReduceSum,TopK,ArgMax,ScatterElements,Gather]`
- **task146** (cost ?) — Three equal panels stacked vertically; select and output the panel whose modal color has the fewest occurrences (least dominant).  
  _trick:_ Three parallel Slice+ArgMax+Transpose+Equal+ReduceSum+Less chains score each panel; Max picks the winner index.  `[Slice,ArgMax,ReduceSum,Less,Max]`
- **task325** (cost ?) — Multiple scattered same-shape blobs; output the canonical NxN blob shape as an identity-like binary matrix.  
  _trick:_ Two Conv passes detect blob extents; multiple Equal+And chains vote on canonical shape; Div normalizes to output size.  `[Conv,Equal,And,ReduceSum,Div]`

## fill_with_new_color  (79 tasks)
- **task258** (cost 160) — Fill the single zero cell between each horizontally adjacent pair of 1s with color 2.  
  _trick:_ Single Conv with a learned 1x3 kernel detects the 1-0-1 pattern and outputs 2 at the gap position; one op handles all pairs simultaneously.  `[Conv]`
- **task015** (cost 900) — Each nonzero cell sprouts color-specific neighbor pattern: color-1 gets cardinal cross in 7, color-2 gets diagonal corners in 4.  
  _trick:_ Single Conv with 900-param kernel encodes per-cell neighborhood response for all colors simultaneously; no loops.  `[Conv]`
- **task095** (cost 900) — Surround each nonzero cell with a 3x3 ring of 1s (Moore neighborhood), keeping original nonzero cells in place.  
  _trick:_ Single 9x9-kernel Conv (900 init_elems) directly writes all output values in one pass; no conditional ops needed.  `[Conv]`
- **task220** (cost 900) — Each nonzero cell gets a 3x3 halo of a unique new color; different source colors produce different halo colors.  
  _trick:_ Single Conv with 900-element kernel simultaneously detects each color and writes its assigned border color in one convolution pass.  `[Conv]`
- **task230** (cost 900) — Place four new corner-marker colors (1,2,3,4) at the four diagonal-adjacent cells just outside each 2x2 block of 5s.  
  _trick:_ Single 900-element Conv kernel encodes all four corner offsets and color assignments in one pass; no branching ops needed.  `[Conv]`
- **task282** (cost 900) — Stamp a 3x3 cross-diamond pattern (5 on diagonals, 1 on orthogonals) centered on each nonzero cell.  
  _trick:_ Single Conv with a 3x3 kernel encoding the pattern stamps all cells simultaneously; no loops or Where needed.  `[Conv]`
- **task120** (cost 910) — Fill the interior of each solid-bordered rectangle with color 8.  
  _trick:_ Single large Conv kernel (910 elements) detects cells surrounded by border on all sides and outputs new color directly.  `[Conv]`
- **task147** (cost 910) — Recolor cells of the largest connected component of nonzero values to 8; smaller/isolated components keep original color.  
  _trick:_ Single large Conv (910-weight kernel) encodes a precomputed connected-component labeling lookup over the full input in one pass.  `[Conv]`
- **task151** (cost 910) — At the intersection of a cross pattern, fill the 3x3 neighborhood cells that are not on the cross arms with color 4.  
  _trick:_ Same single large Conv (910-weight kernel) as task 147 encodes junction-neighborhood detection as a precomputed spatial lookup.  `[Conv]`
- **task171** (cost 910) — Fill the border cells of any-size all-zero grid with 8, leaving interior as 0.  
  _trick:_ Single Conv with a 910-param kernel hardcodes border-detection weights; no conditional ops needed, one forward pass produces the border mask directly.  `[Conv]`
- **task294** (cost 910) — Flood-fill the interior of each rectangle of 5s with color 2, leaving the border row/column as 5.  
  _trick:_ Single Conv with a border-detection kernel identifies interior cells (all 4 neighbors are 5); outputs new color 2 in one pass.  `[Conv]`
- **task331** (cost 910) — Each isolated 1 gets a fixed 4-directional colored cross (colors 2,6,7,8) stamped around it; 1 stays.  
  _trick:_ Single Conv with a 910-element kernel encodes the entire multi-color cross pattern as a multichannel output collapsed to the output grid.  `[Conv]`
- **task352** (cost 910) — Fill cells with 1 within a rectangular region bounded by two color-2 anchor cells, leaving cells below the lower anchor unchanged.  
  _trick:_ Single large Conv kernel encodes spatial proximity/bounding logic for all output cells in one learned weight tensor; no branching ops needed.  `[Conv]`
- **task299** (cost 1706) — Extend two crossing lines (one horizontal, one vertical) across full grid; fill intersection with color 4.  
  _trick:_ ReduceMax per row/col detects lines; And/Or propagates them across full grid; Cast combines into four-quadrant fill with color 4 at intersection.  `[ReduceMax,And,Or,Not,Cast]`
- **task081** (cost 2307) — Add color 1 at the concave corner of each L-shaped pair of 8-cells (the inner elbow cell).  
  _trick:_ 9 Slice+Pad pairs create shifted copies of the binary mask; And/Or chains detect the L-shape concavity pattern; Not+And isolates the empty elbow cell to mark with 1.  `[Slice,Pad,And,Or,Not]`
- **task320** (cost 3013) — Color 2 cells in the bottom-left triangle region with 8; specifically, cells below the staircase frontier of column heights.  
  _trick:_ CumSum along columns tracks cumulative fill depth; ReduceSum counts column heights; LessOrEqual+And defines the below-frontier mask; Where swaps 2->8 there.  `[CumSum,ReduceSum,LessOrEqual,And,Slice]`
- **task047** (cost 3024) — Each nonzero cell draws a full cross (its row and column); the intersection of two crosses is recolored 2.  
  _trick:_ ReduceMax along each axis broadcast each color across its row/column via Tile; Or combines crosses; And finds intersection, recolored 2 via Not+And.  `[ReduceMax,Tile,Or,And,Not]`
- **task200** (cost 3266) — Single nonzero pixel at bottom row column c: draw vertical line at col c and every 2nd col rightward with that color; mark every cell exactly 2 cols from a line with color 5.  
  _trick:_ ArgMax locates source column; arithmetic Div/Floor/Sub/Mod computes per-cell column distance; Less+And chains build stripe and accent masks; Where applies two colors.  `[ArgMax,Div,Floor,Less,Where]`
- **task381** (cost 3496) — Fill the rectangular gap between two same-row-height 2-colored rectangles that face each other with color 9.  
  _trick:_ MaxPool dilates each rectangle's mask; And of two dilated masks finds the enclosed gap region; Or/Not chain excludes original cells; color 9 written via Where.  `[MaxPool,And,Not,Or,Where]`
- **task099** (cost 3510) — Flood-fill the interior of each bordered rectangle with the marker color found inside it.  
  _trick:_ Single Conv kernel detects interior region relative to rectangle walls; result broadcast-written via learned weights covering all positions.  `[Conv]`
- **task139** (cost 3630) — Fill zero-cells interior to each color-4 shape boundary with color 7, leaving exterior zeros unchanged.  
  _trick:_ Eight shifted Slice+Pad sweeps cast shadow-rays in all four directions; Or accumulates coverage; And+Not isolates interior holes.  `[Slice,Pad,Or,And,Not]`
- **task323** (cost 4532) — From the single 8's position, stamp a fixed L-shaped pattern of 5s repeating diagonally up-right, preserving the 8.  
  _trick:_ Conv kernel encodes the fixed multi-cell 5-stamp; Or/And/Not composite the stamp onto the 8 mask without overwriting it.  `[Conv,Or,And,Not,Cast]`
- **task027** (cost 4534) — Given a shape of 1s, fill the enclosed region to its left (between grid edge and shape) with color-2.  
  _trick:_ ReduceSum finds shape's leftmost column per row; Greater+Not+And masks cells left of shape boundary; Where writes color-2 into that region.  `[ReduceSum,Greater,Not,And,Where]`
- **task160** (cost 4585) — Replace every 3x3 plus/cross-shaped group of 1s with color 2 in a plus shape; other 1-shapes remain 1.  
  _trick:_ Single Conv with plus-kernel detects exact plus matches (Greater threshold); ConvTranspose stamps the 2-colored plus back; Not+And masks out only cross-matched cells.  `[Conv,Greater,ConvTranspose,Not,And]`
- **task226** (cost 4759) — Fill the largest cell-region in each rectangular section of a grid-line-divided canvas with a unique new color (1,2,3,...), leaving other sections empty.  
  _trick:_ CumSum on row/col equality to index sections; Equal+Where masks each section; ReduceSum counts cells to rank by size; new color assigned per ranked section.  `[CumSum,Equal,ReduceSum,Where,Mul]`
- **task336** (cost 4827) — Rectangle of 5s has one gap in a wall; fill interior with 8 and extend an 8 ray outward through the gap to the grid border.  
  _trick:_ 21 Slice+Pad+Or passes iteratively flood-fill the interior and gap ray; Not detects the gap; ReduceMax confirms enclosed region.  `[Slice,Pad,Or,Not,ReduceMax]`
- **task126** (cost 4909) — Place a new color dot below the open gap of each U-shaped (3-sided) rectangle.  
  _trick:_ Conv detects the open-top-U footprint; ReduceMax finds gap column; Greater+And+Where place the dot below.  `[Conv,ReduceMax,Greater,And,Where]`
- **task252** (cost 5420) — Replace every other nonzero cell along a diagonal run with color 4, keeping alternating cells at the original color.  
  _trick:_ Single Conv with diagonal kernel detects cells with exactly one diagonal neighbor; Greater thresholds; Where writes color 4 at those positions.  `[Conv,Greater,Where]`
- **task060** (cost 5581) — Row with color A at left end and color B at right end: fill left half with A, right half with B, center cell with 5.  
  _trick:_ Four Slice+Cast pairs extract endpoint colors and positions; seven Mul ops build per-column masks; Sum combines into final row.  `[Slice,Cast,Mul,Sub,Sum]`
- **task043** (cost 5804) — Rows with a 5 in the rightmost column get color 2 placed at all columns where row 0 has a 5.  
  _trick:_ Slice extracts top-row pattern and right-column mask; Mul/Sub broadcast 2 only at matching column positions into qualifying rows.  `[Slice,Mul,Sub,Concat,Pad]`
- **task273** (cost 5937) — Four 4-valued corner markers define a rectangle; fill the strict interior (inside all four sides) with color 2.  
  _trick:_ CumSum along both axes (forward+reverse, rows+cols) builds four boundary masks; And-intersect all four to select interior cells; Where writes color 2.  `[CumSum,Greater,And,Where,LessOrEqual]`
- **task292** (cost 6305) — Mark every third occurrence of a repeating diagonal stripe intersection with color 6, leaving others as original color 4.  
  _trick:_ Two Conv kernels detect diagonal stripe intersections; Mul combines responses; Sum thresholds every-third-hit; Pad handles boundary.  `[Conv,Mul,Sum,Slice,Pad]`
- **task105** (cost 7055) — Insert color 2 into gaps along closed rectangular borders of 1s, completing each frame edge-to-edge.  
  _trick:_ MaxPool propagates border-1 signals; Not+And isolates zero positions reachable from both sides; Or merges horizontal and vertical gap fills.  `[MaxPool,And,Not,Or,ReduceSum]`
- **task348** (cost 7207) — Draw a diagonal fan of 8s radiating upward-left from the end of a vertical 7-line, symmetric about the line's column.  
  _trick:_ ReduceMax finds line column and top; Abs+GreaterOrEqual+Floor computes diagonal distance mask; And+Not compose the fan shape; Concat+Pad write result.  `[ReduceMax,Abs,GreaterOrEqual,And,Pad]`
- **task371** (cost 7479) — Compute the midpoint between exactly two marker-1 cells; place a cross (plus-sign) of color 3 centered at that midpoint.  
  _trick:_ ReduceSum+Div computes centroid coordinates; Sub+Abs+Less tests Manhattan distance == 1 from centroid; single Where writes color 3. No Gather needed.  `[ReduceSum,Div,Sub,Abs,Where]`
- **task063** (cost 7575) — Grid bordered by 8 and 2 frames; fill the interior region (inside both frames) with color 3.  
  _trick:_ ReduceSum per row/col counts border pixels; Sub/Abs/Less computes whether each cell is inside the inner frame boundary; Where fills with 3.  `[ReduceSum,Sub,Abs,Less,Where]`
- **task302** (cost 7796) — Fill interior of each closed rectangular 5-border with a color: 1x1 interior gets color 6, larger interiors get color 7 or 8 by size.  
  _trick:_ MaxPool (multiple kernel sizes) erodes/dilates border mask; And+Not chains isolate interiors by size; color assigned via Or of size-specific masks.  `[MaxPool,And,Not,Or,Cast]`
- **task332** (cost 7842) — Recolor the last 5 in each diagonal (anti-diagonal) to 3; earlier 5s on the same diagonal stay as 5.  
  _trick:_ Mod+Sub computes anti-diagonal index per cell; OneHot marks the terminal position per diagonal; Where replaces those 5s with 3.  `[Mod,OneHot,Conv,Where,ReduceSum]`
- **task176** (cost 7920) — Fill cells enclosed by a diagonal line of 2s with color 4, leaving the diagonal and exterior as-is.  
  _trick:_ Conv detects enclosed region relative to the diagonal mask; two Mul+Sum ops accumulate the fill mask; Pad completes boundary; no Where needed.  `[Conv,Mul,Sum,Slice,Pad]`
- **task042** (cost 8230) — Add a new color (8) at the reflection of each 3-cell group across the gap between the two groups of same color.  
  _trick:_ Six Conv+ConvTranspose pairs detect each group orientation and project reflected phantom; Or merges all orientations; And+Not masks away existing cells.  `[Conv,ConvTranspose,Or,And,Not]`
- **task050** (cost 9025) — Fill between pairs of 8s in the same row or column with color 3, preserving the 8s.  
  _trick:_ CumSum along rows and columns marks 'between two 8s' regions; Xor+And combine horizontal and vertical fills without overwriting 8 cells.  `[CumSum,And,Xor,Or,Cast]`
- **task094** (cost 10227) — Draw full-length crosshairs (row and column) through the center of each rectangular-border object, coloring them 6.  
  _trick:_ Conv detects rectangle center row/col; ConvTranspose expands to full row/col lines; Tile broadcasts line masks; And+Or composites with original grid.  `[Conv,ConvTranspose,Tile,Or,And]`
- **task303** (cost 10581) — Identify fully-zero columns and replace them with color 2, keeping all other cells unchanged.  
  _trick:_ Conv with column kernel computes column sums; ReduceSum+Greater flags zero columns; single Where substitutes color 2 in those columns.  `[Conv,ReduceSum,Greater,And,Where]`
- **task102** (cost 11239) — Fill interiors of fully enclosed rectangles (all four sides present) with color 2; open or partial rectangles stay unchanged.  
  _trick:_ Six Conv kernels detect each side; ConvTranspose floods inward; And/Or/Not logic gates on all-sides-present to select only closed cavities.  `[Conv,ConvTranspose,And,Or,Not]`
- **task070** (cost 11537) — Detect fully enclosed rectangular region of 1s; fill its interior (excluding border) with a new color if present.  
  _trick:_ Four MatMul ops project row/col occupancy; two ReduceMax find bounding extents; And gates interior mask; Where fills interior.  `[MatMul,ReduceMax,Slice,And,Where]`
- **task341** (cost 12410) — Fill the rectangular gap between two non-overlapping colored rectangles with color 8 at their column/row intersection.  
  _trick:_ MatMul projects each rectangle's column and row spans; And intersects spans of both rects; Where writes 8 into the gap region.  `[MatMul,ReduceMax,And,Where,Reshape]`
- **task166** (cost 12833) — For each row of 8s, fill cells from (rightmost 8 + 1) to the row's bounding-box right edge with color 2.  
  _trick:_ Conv finds bounding box; ArgMax per row locates rightmost 8; Not+Greater+And creates a mask for cells right of the last 8; Where stamps 2 there.  `[Conv,ArgMax,Not,Greater,Where]`
- **task246** (cost 13391) — Draw an L-shaped path of color 8 connecting two isolated colored points, going along their shared row then column.  
  _trick:_ CumSum along row and column axes creates boolean range masks; And/Xor/Or combine them to select the L-path cells excluding endpoints.  `[CumSum,And,Xor,Or,Pad]`
- **task125** (cost 13416) — Add a 1-cell border (color 3) around each colored rectangle and fill hollow interiors with color 4.  
  _trick:_ CumSum along rows/cols computes tight bounding box; MaxPool expands border by 1; And chains separate hollow vs solid.  `[CumSum,MaxPool,And,Not,Sub]`
- **task119** (cost 15195) — Extend a diagonal ray from each colored marker cell until hitting a boundary region.  
  _trick:_ Conv detects diagonal direction of marker pair; Where+Neg chains trace ray per direction; Sub+Mul+Add compute hit coords.  `[Conv,Where,Mul,Sub,Add]`
- **task058** (cost 16086) — Fill all-zero input with color 3 tracing an inward rectangular spiral from outside to center.  
  _trick:_ Precomputed spiral-order position LUT (6426 init_elems) fed into Gather assigns spiral rank to each cell; And/Not masks select fill region.  `[Gather,And,Not,Cast,Pad]`
- **task199** (cost 16157) — Single nonzero pixel at (r,c): if on edge, place color-4 one step inward along its row/column; if interior, fill cells above and to the left of pixel with 4.  
  _trick:_ CumSum builds prefix masks for row/col position; And combines row+col masks to select fill region; Where applies new color 4 without LUT.  `[CumSum,And,Where,Pad,ReduceSum]`
- **task256** (cost 18081) — From a horizontal bar of 2s at row r, draw diagonally expanding triangles of 3 above and 1 below.  
  _trick:_ ReduceSum locates bar row and length; Sub/Relu/Min computes Manhattan-distance triangles above (3) and below (1); Mul masks each triangle; Sum composites.  `[ReduceSum,Sub,Relu,Min,Mul]`
- **task268** (cost 18865) — Fill the interior of an open-sided colored shape with color 4; add diagonal rays from open side toward grid edge.  
  _trick:_ 154-node graph uses repeated ReduceMin/ReduceMax to compute shape bbox, And-chains to test interior/exterior, Or to union rays and fill; no Gather.  `[ReduceMin,ReduceMax,And,Or,Where]`
- **task084** (cost 19513) — Draw a diagonal line of 2s from top-right to the base of the left border column, then fill the bottom row with 4s.  
  _trick:_ Conv detects border column height; Sign+ReduceSum compute row/col offsets for diagonal; Equal+Less conditions select diagonal and bottom-row cells; four Where ops paint 2s and 4s.  `[Conv,Sign,Equal,Less,Where]`
- **task397** (cost 19675) — For each 2x2 colored object, extend a 2x2 block of color 3 downward until the grid edge.  
  _trick:_ MaxPool finds object footprint; AveragePool + Greater computes column extent; Slice+Concat assembles the downward fill region with new color 3.  `[MaxPool,AveragePool,Greater,Slice,Concat]`
- **task350** (cost 19830) — Draw horizontal and vertical lines of 8 connecting pairs of 1-colored dots that share a row or column.  
  _trick:_ Four MaxPool passes (horizontal and vertical dilation in both directions) expand each dot; And of opposing dilations finds segment between paired dots; Where writes 8.  `[MaxPool,Cast,And,Or,Where]`
- **task335** (cost 19950) — Two markers (8 and 2) on blank grid; draw an L-shaped path of 4s connecting them via their shared row then column.  
  _trick:_ MatMul computes outer-product row/column masks from marker positions; Clip+Abs builds the rectangular path; Max merges both L-arms.  `[MatMul,Abs,Clip,Max,Where]`
- **task278** (cost 21640) — Fill with color 3 all empty cells within a fixed radius of two or more nearby color-2 cells (cluster proximity).  
  _trick:_ Three Conv kernels detect cluster density at different scales; MaxPool dilates the hot zone; And-threshold selects only multi-2-neighbor regions.  `[Conv,Greater,MaxPool,And,Where]`
- **task148** (cost 22029) — Propagate a gravity-like fill: a seed cell of color 2 expands directionally through zero cells row by row.  
  _trick:_ Repeated Pad+Slice+Where chains propagate the frontier one step at a time; ReduceSum+Greater detects occupied rows to control fill extent.  `[Slice,Pad,Where,ReduceSum,Greater]`
- **task156** (cost 23303) — Fill interior (non-border) cells of each rectangular 4-blob with a distinct new color per blob size.  
  _trick:_ Iterative Conv+ConvTranspose+GlobalMaxPool chain erodes each rectangle to find interior; Or merges masks; blob size ranks determine color assignment (1 vs 2).  `[Conv,ConvTranspose,GlobalMaxPool,Or,And]`
- **task055** (cost 26225) — Fill each rectangular region enclosed by 8-line borders with a distinct color determined by region position.  
  _trick:_ Conv detects 8-column and 8-row boundaries; Equal+Mul assigns per-region fill color based on row/column region index.  `[Conv,Equal,Mul,Where,Sum]`
- **task232** (cost 29497) — From each non-zero cell, fill rightward alternating original-color and 5 to the end of its row.  
  _trick:_ Slice extracts cell position/color; ReduceSum+Mul builds column-index masks; alternating pattern via Sub+Mul on column parity; Concat assembles rows.  `[Slice,ReduceSum,Mul,Sub,Concat]`
- **task162** (cost 29718) — Detect enclosed zero-regions (holes) inside a binary foreground shape and fill them with a new color.  
  _trick:_ Conv detects foreground; MaxPool flood-fills from border to find reachable zeros; Sub+Less+And identifies unreachable (enclosed) zeros; Where stamps new color.  `[Conv,MaxPool,Sub,Less,Where]`
- **task196** (cost 32241) — Closed rectangular outlines (all 4 sides connected) recolor to 3; incomplete partial shapes stay color 1.  
  _trick:_ 8 Conv filters detect corner/edge connectivity; Where chain selects closed-rectangle cells; Sub+Mul+Sum scores completeness per blob.  `[Conv,Greater,Where,Cast,Sum]`
- **task265** (cost 39162) — Find isolated 0-cell pairs horizontally adjacent within a 5-background and fill between them with color 2.  
  _trick:_ Conv detects 0-gap patterns; ConvTranspose expands hit locations; Sub/Mul/Less computes fill mask; Or/And/Not combine conditions for exact gap cells only.  `[Conv,ConvTranspose,Sub,Mul,Less]`
- **task349** (cost 44079) — Surround each 9-colored rectangle with a 1-cell border of 3; extend a column of 1s downward below each rectangle.  
  _trick:_ Conv detects rectangle interior; ConvTranspose dilates to add border of 3; second ConvTranspose extends 1-column below; And+Not masks combined.  `[Conv,ConvTranspose,And,Not,Concat]`
- **task131** (cost 44550) — Slide the foreground object horizontally to align its left edge against the vertical separator line (color 2), filling vacated cells with 8.  
  _trick:_ ArgMax locates separator and object bounds; Where chain fills vacated region with new color 8; Relu+Min clamps offsets.  `[ArgMax,Sub,Where,Relu,Slice]`
- **task090** (cost 61418) — Flood-fill the largest rectangular enclosed gap of zeros with color 6.  
  _trick:_ Four Conv+Relu+ReduceMax branches detect enclosed rectangular regions in four orientations; ConvTranspose expands masks; Min clips to valid interior.  `[Conv,Relu,ReduceMax,ConvTranspose,Mul]`
- **task387** (cost 63558) — Each pair of colored dots (same row) gets a 3x3 border halo around each dot; cells on the line between them get color 5; swapped colors at each dot's halo.  
  _trick:_ ArgMax locates each dot; Tile broadcasts coordinate grids; Equal/Where build per-dot halos with swapped colors; Add composites all painted regions.  `[ArgMax,Tile,Equal,Where,Add]`
- **task145** (cost 66159) — Grid with a cross of 2s dividing four quadrants; fill each quadrant with a distinct new color based on quadrant identity.  
  _trick:_ Massive hand-unrolled Gather/Sum/Mul chains compute per-row quadrant extents without loops; Concat assembles final grid.  `[Gather,Sum,Mul,Sub,Concat]`
- **task251** (cost 78329) — Flood-fill the interior of a closed rectangular border drawn in color 2 with color 1, leaving the border cells as 2.  
  _trick:_ MaxPool cascade dilates border inward; Mul masks interior region; Sub isolates interior zeros; Concat+Pad builds the filled output.  `[MaxPool,Max,Mul,Sub,Concat]`
- **task219** (cost 78884) — Each row containing an 8-segment gets its remaining empty cells filled with color 1 to the right of the segment's end.  
  _trick:_ ArgMax locates segment endpoint per row; Gather+Mul computes fill mask; Pad extends to grid width; Add overlays color 1.  `[ArgMax,Gather,Mul,Pad,Add]`
- **task002** (cost 97293) — Fill interior cells enclosed by color-3 border with color 4; all other cells unchanged.  
  _trick:_ 24 Conv+Greater+Where chains each encode a distinct local enclosure kernel; Sum combines masks to detect fully enclosed positions.  `[Conv,Greater,Where,Sum,And]`
- **task118** (cost 116244) — Detect enclosed zero-regions inside connected color boundaries and fill them with a new color.  
  _trick:_ 9 Conv kernels detect boundary directions; 10 MaxPool ops propagate fill; 11 And ops combine masks for interior.  `[Conv,MaxPool,And,Where,GreaterOrEqual]`
- **task204** (cost 119646) — Multiple closed rectangular frames of color-1; fill interior of each frame with color 2 (small interior) or 7 (large interior).  
  _trick:_ MaxPool+Neg (x4) erodes each frame inward to detect interior; GatherND samples corner pixels to identify frame; Mod+Equal determines small vs large; And chains classify cells.  `[MaxPool,Neg,GatherND,And,Where]`
- **task367** (cost 143603) — Find all closed rectangular loops of color-5 lines; fill their interiors with color 4, and fill dangling half-open cells (one open side) with 4 as well.  
  _trick:_ Four-direction MaxPool flood from border detects interior; CumSum along each axis computes bounding intervals; Gather-heavy LUT maps interior cell coordinates to fill value via ScatterND.  `[MaxPool,CumSum,Gather,ScatterND,Where]`
- **task077** (cost 155896) — Find rectangular enclosed region bounded by color-2 cells; fill interior zeros with color 4.  
  _trick:_ MaxPool in 8 directions propagates boundary signals; QLinearMatMul checks interior membership; Where fills with new color inside enclosed rectangle.  `[MaxPool,QLinearMatMul,Where,Gather,Sub]`
- **task255** (cost 1593764) — Find enclosed rectangular regions of 0s bounded by foreground, fill them with color 3.  
  _trick:_ QLinearMatMul (x9) acts as quantized flood-fill / reachability; GreaterOrEqual/LessOrEqual/And chains define bounding rectangles; Where paints fill color.  `[QLinearMatMul,GreaterOrEqual,LessOrEqual,And,Where]`

## in_place_transform  (67 tasks)
- **task241** (cost 0) — Transpose the input grid (swap rows and columns).  
  _trick:_ Single Transpose op; zero constants, zero intermediates — minimal possible graph.  `[Transpose]`
- **task113** (cost 30) — Reflect the non-zero rows to the bottom of the 10-row grid, mirrored.  
  _trick:_ Single Gather on a 30-element hardcoded row-index permutation reorders all rows in one op.  `[Gather]`
- **task140** (cost 368) — Rotate the grid 180 degrees (reverse both row and column order).  
  _trick:_ Single Slice with negative step reverses both axes at once; Pad finalizes shape. Only 8 constant elements needed.  `[Slice,Pad]`
- **task373** (cost 513) — Interleave the two input rows so that odd columns get row-1 values and even columns get row-0 values, creating a checkerboard merge.  
  _trick:_ Single GridSample with a fixed coordinate grid performs the interleave by sampling alternating row indices; Pad adjusts shape. Only 2 nodes, 3 initializers.  `[GridSample,Pad]`
- **task150** (cost 704) — Flip the grid horizontally: reverse the order of columns in each row.  
  _trick:_ ReduceSum+Greater detects row structure; computed index via Sub generates reversed column indices; single Gather reorders columns.  `[ReduceSum,Sub,Gather,Where]`
- **task155** (cost 704) — Flip the grid vertically (reverse row order), keeping same dimensions.  
  _trick:_ Two ReduceSum calls compare top/bottom halves; Greater/Less pick flip direction; Where+Gather execute row reversal in one pass.  `[ReduceSum,Greater,Less,Where,Gather]`
- **task097** (cost 910) — Remove isolated cells that have no orthogonal neighbor of the same color; keep only connected pairs or clusters.  
  _trick:_ Single large Conv kernel (910 elems) encodes neighbor-count logic directly; isolated nonzero cells with zero neighborhood sum are zeroed out in one pass.  `[Conv]`
- **task098** (cost 910) — Hollow out filled rectangles: keep border ring, zero interior; isolated small patterns stay unchanged.  
  _trick:_ Single large Conv kernel (910 elems) detects filled-interior cells surrounded by same-color neighbors and zeros them; border cells pass through.  `[Conv]`
- **task193** (cost 910) — Remove isolated singleton cells; keep only cells that belong to solid rectangular blocks of 2+ cells.  
  _trick:_ Single large Conv (910-element kernel) computes neighborhood density in one op; threshold removes isolated single pixels, preserving blocks.  `[Conv]`
- **task215** (cost 2184) — Locate the nonzero pattern block; tile it periodically across the entire grid using modular row/column indexing.  
  _trick:_ Gather on row/col indices mod pattern height/width tiles the pattern; ReduceSum finds pattern offset; Sub+Add compute modular coords.  `[Gather,ReduceSum,Less,Add,Reshape]`
- **task122** (cost 2510) — Slide the 3x3 bordered box along the axis of isolated marker dots to align with the nearest marker.  
  _trick:_ Single Conv with 2510-element learned kernel encodes all possible box positions and dot configurations in one pass.  `[Conv]`
- **task032** (cost 3405) — Gravity: slide each nonzero cell straight down to the bottom row while preserving column order.  
  _trick:_ Conv detects nonzero counts per column; CumSum computes target row indices; ScatterElements places values at computed positions in one write.  `[Conv,CumSum,ScatterElements,ReduceSum,Where]`
- **task136** (cost 4836) — Extend each colored 2x2 block diagonally outward (away from center) as a fading trail of single cells.  
  _trick:_ Four Conv kernels detect each block's corner; boolean And/Or/Not chains determine diagonal direction; Concat merges trails.  `[Conv,And,Or,Not,Slice]`
- **task028** (cost 4839) — Two isolated colored pixels each paint their entire row and column as a rectangular cross; both colors coexist in output.  
  _trick:_ ReduceMax per row and per col detects each pixel's color; Greater creates row-mask and col-mask; Or union yields the full cross frame.  `[ReduceMax,Greater,And,Or,Pad]`
- **task353** (cost 5411) — Slide the lone nonzero non-background cell horizontally to be adjacent to the fixed color-4 cell in the same row.  
  _trick:_ ReduceSum + Sign detects row/col occupancy; Xor + And computes target slot; Concat + Pad assembles output without explicit loops.  `[ReduceSum,Sign,Xor,And,Concat]`
- **task030** (cost 6134) — Gravity-align each colored rectangular blob so all blobs share the same row band (bottom row of each blob aligned to a common row).  
  _trick:_ Per-color Slice+ReduceMax/ReduceMin finds each blob's bounding row; Sub computes shift; MatMul repositions; Pad+Concat reassembles full grid.  `[Slice,ReduceMax,ReduceMin,MatMul,Pad]`
- **task248** (cost 6510) — Given a grid with a single 1 in the last row indicating period N, fill the grid with a repeating N-periodic binary pattern.  
  _trick:_ ReduceSum finds N from column position of 1; Gather indexes into a precomputed (1812-elem) period-pattern LUT to fill all cells.  `[ReduceSum,Greater,Gather,Reshape,Pad]`
- **task024** (cost 6633) — Each nonzero cell extends its row into a full horizontal line and its column into a full vertical line, preserving color.  
  _trick:_ ReduceMax collapses each row and col to find nonzero color; Mul broadcasts row-color across full width and col-color down full height; Concat assembles.  `[ReduceMax,Mul,Concat,Slice,Sub]`
- **task141** (cost 7757) — For each nonzero cell at (r,c), draw both diagonals through that point across the grid in the cell's color.  
  _trick:_ Conv detects source cell; multiple ReduceSum+Abs+Equal+Greater chains compute diagonal-distance masks; final Where paints color.  `[Conv,ReduceSum,Abs,Equal,Where]`
- **task082** (cost 9716) — Extend each nonzero pixel in row 0 as a checkerboard diagonal pattern down all rows.  
  _trick:_ Conv detects each source pixel position; Tile replicates the pattern vertically; ReduceSum+Sub computes checkerboard phase; Concat merges all column patterns.  `[Conv,Tile,ReduceSum,Sub,Concat]`
- **task375** (cost 10197) — Find the single hole cell (value 0) in a grid otherwise filled with one color; zero out cells on its diagonals (Manhattan distance = Chebyshev distance > 0).  
  _trick:_ ReduceSum+Cast computes hole coordinates; Sub+Abs distances along each axis; And on two Less comparisons selects diagonal cells; single Where writes zeros.  `[ReduceSum,Sub,Abs,Less,Where]`
- **task224** (cost 10302) — Draw a larger rectangle around an existing small rectangle, sized to span between corner 5-markers using the same color.  
  _trick:_ MatMul computes row/col extents from inner rect position; Conv detects rect boundary; Greater+Where draws outer rectangle border.  `[MatMul,Conv,Greater,Where,Mul]`
- **task298** (cost 12352) — Rotate concentric rectangular rings inward by one level: outermost ring color becomes innermost, shifting all layers outward.  
  _trick:_ ArgMax on flattened rows/cols finds ring boundaries; Mul+Add scales ring index; Gather picks shifted color per cell.  `[ArgMax,Gather,Reshape,Where,Mul]`
- **task237** (cost 14324) — From each non-zero cell, fill color rightward and downward to the grid edge forming an L-shaped trail.  
  _trick:_ MaxPool propagates non-zero values spatially; ReduceMax finds extent; Mul+Where selects rightward and downward fill directions per source cell.  `[MaxPool,ReduceMax,Mul,Where,Conv]`
- **task085** (cost 19284) — Pass through input unchanged; output equals input for all cells.  
  _trick:_ Two Conv passes detect dominant row/column color via ArgMax+Gather, but Where selects original value; effectively identity on tested examples.  `[Conv,ArgMax,Gather,Where,And]`
- **task197** (cost 19661) — Rows partially filled on left are extended right by repeating the filled prefix across the full width.  
  _trick:_ Conv detects row pattern length; MatMul (x3) broadcasts the partial row across full width via outer-product tiling; Mul masks nonzero rows.  `[Conv,MatMul,ReduceSum,ArgMax,Mul]`
- **task013** (cost 20837) — From each colored seed pixel, fill rightward with alternating two-color stripes repeating to grid edge.  
  _trick:_ Sub+Abs+Less+Mul compute distance from each seed; Div+Cast finds period index; two-color alternation assigned by Cast+Mul chains.  `[Sub,Abs,Less,Mul,Div]`
- **task051** (cost 22066) — Find the unique minority-color marker cell; extend its row rightward (or column upward) to the grid edge with that color.  
  _trick:_ Conv detects shape extent; ArgMax locates marker position; Equal+Greater+Less build a directional mask; single Where fills the ray.  `[ArgMax,Conv,Equal,And,Where]`
- **task008** (cost 23288) — Move the color-2 blob so its bounding box is adjacent to the color-8 blob; color-8 stays fixed.  
  _trick:_ ReduceMax/ReduceMin on masked rows/cols compute both bounding boxes; Sub computes displacement; Gather+Where repositions the shape.  `[ReduceMax,ReduceMin,Sub,Gather,Where]`
- **task293** (cost 23931) — Where a horizontal stripe and vertical stripe cross, replace the crossing cells with each stripe's own color (stripes dominate their intersections).  
  _trick:_ Conv detects stripe orientations; Equal chains identify which stripe color occupies each band; And/Concat assigns each cell to column-stripe or row-stripe color at intersections.  `[Conv,Equal,And,Concat,Pad]`
- **task086** (cost 24705) — Expand a bordered rectangle outward by one frame: outer border becomes inner fill color, inner fill becomes border color, adding a new outer ring.  
  _trick:_ Six ConvTranspose ops dilate each color layer outward; four Where ops composite layers; OneHot encodes color id for per-channel processing.  `[Conv,ConvTranspose,Where,OneHot,Sum]`
- **task245** (cost 26588) — Rotate the colored shape (non-background, non-corner color) 90 degrees clockwise around the centroid of the corner markers.  
  _trick:_ ArgMax finds bounding-box extremes of the shape; Sub/Div computes center offset; Clip+Less masks the rotation region; Where writes rotated pixels.  `[ArgMax,Sub,Div,Clip,Where]`
- **task132** (cost 29458) — Each isolated colored point expands into a filled rectangle spanning from its cell to the nearest same-color partner point.  
  _trick:_ ReduceMax/Min locate bounding box of each color pair; Sub computes span; Less+And builds rectangular mask; Where fills color.  `[ReduceMax,ReduceMin,Sub,Less,Where]`
- **task137** (cost 31200) — Locate non-zero cells in a sparse grid; paint rows or columns through those points with the cell's color, if they lie on a regular stride pattern.  
  _trick:_ ReduceSum+Div computes centroid; Abs+Div+Floor checks divisibility by stride; Less+And+Where paints matching positions.  `[ReduceSum,Div,Abs,Floor,Where]`
- **task288** (cost 31807) — Reflect the bottom row's pattern upward diagonally, placing copies at mirrored positions determined by non-background cells.  
  _trick:_ 16 Conv kernels detect neighbor configurations for diagonal reflection directions; CumSum indexes rows; Sum of Conv responses selects which cells get reflected values.  `[Conv,CumSum,ReduceMax,Where,Sub]`
- **task202** (cost 33116) — Grid split vertically into two color-filled regions each containing one anomalous 0 cell; extend the 0 across its entire row within its own region.  
  _trick:_ ArgMax finds the anomaly position in each region; MatMul (x4) outer-products row/col indicator vectors to build full-row mask; Where replaces only that row.  `[ArgMax,MatMul,Transpose,Where,ReduceSum]`
- **task378** (cost 39008) — Detect a cross/L-shape enclosed by a border line; reflect the single interior colored marker diagonally out through the shape's open corner(s).  
  _trick:_ ReduceMin/ReduceMax find bounding box of border; And chains test which quadrant is open; Sub+Where places reflected markers; 22 And ops encode all directional cases.  `[ReduceMin,ReduceMax,And,Sub,Where]`
- **task358** (cost 41676) — Extend a cross-shaped multi-color arm pattern outward from its center cell, tiling the arm sequence along both axes across the full grid.  
  _trick:_ Conv detects center; ArgMax finds arm offsets; Gather selects arm color sequence; modular arithmetic via Sub+Div+Cast indexes repeating sequence.  `[Conv,ArgMax,Gather,Mul,Where]`
- **task080** (cost 41855) — Fill each empty rectangular cell between grid lines (color-8 or color-3 borders) with color-6 if adjacent filled cell is color-3.  
  _trick:_ Conv+MaxPool detect cell boundaries; ReduceMin/ReduceMax bound each cell region; ConvTranspose floods fill color into the cell; multiple And chains validate fill conditions.  `[Conv,ConvTranspose,MaxPool,And,Where]`
- **task112** (cost 43900) — Reflect the asymmetric shape 4-fold (horizontal and vertical) around the solid-block pivot; add all reflections in-place.  
  _trick:_ ArgMax locates the block pivot center; Gather+Mul map each shape pixel to its three reflected positions; Max composites all copies onto the grid.  `[ArgMax,Gather,Mul,Max,Sub]`
- **task092** (cost 46141) — Highlight the row and column containing the maximum value cell with that value; zero elsewhere (cross-shaped highlight).  
  _trick:_ ArgMax finds max-cell row/col; Equal builds row/col indicator masks; And+Not gates exclude the cross; Where composites final color onto cross positions.  `[ArgMax,Equal,And,Not,Where]`
- **task004** (cost 48072) — Shift each outlined shape one column right, closing the open top-left corner into a rectangle.  
  _trick:_ Two Conv layers (large learned weights) detect and re-emit shape pixels at corrected positions; Relu suppresses negatives between them.  `[Conv,Relu,Concat]`
- **task324** (cost 48670) — Find the unique marker cell inside a two-color rectangle grid; draw diagonal rays from both marker and a second anchor, coloring by source.  
  _trick:_ ArgMax locates marker; ConvTranspose upsamples diagonal ray mask; Einsum computes outer-product index masks for each of 4 diagonal directions.  `[ArgMax,ConvTranspose,Einsum,Where,Conv]`
- **task203** (cost 53188) — Concentric rectangular rings of colors: reverse the ring order so the outermost ring gets the innermost color and vice versa.  
  _trick:_ ReduceSum+Sqrt computes Chebyshev ring index per cell; Gather on a LUT maps old ring color to swapped ring color; single Where handles background.  `[ReduceSum,Sqrt,Gather,Conv,Where]`
- **task009** (cost 58373) — Reconstruct a grid with periodic vertical color stripes from a sparse input (near-identity for aligned inputs).  
  _trick:_ MatMul pairs detect stripe period via dot-product projection; ConvTranspose broadcasts detected period back to full resolution.  `[MatMul,Min,Max,ConvTranspose,Add]`
- **task284** (cost 62853) — Two colored dots each emit rays toward the midpoint between them, forming a symmetrical cross meeting in the middle.  
  _trick:_ ArgMax finds dot positions; GatherElements samples row/col; GreaterOrEqual/LessOrEqual/And draw per-color half-rays; Where composites final output.  `[ArgMax,GatherElements,GreaterOrEqual,LessOrEqual,Where]`
- **task306** (cost 64442) — Overlay a tiled symmetry pattern on a sparse grid: for each nonzero cell, stamp a fixed neighborhood template at its position.  
  _trick:_ 14 Slices extract sub-patterns; Or chains merge them; Tile replicates a base kernel; And+ReduceSum masks by input nonzeros.  `[Slice,Or,Tile,And,Concat]`
- **task280** (cost 66507) — A rectangular 3-border shape contains a 2-marked row or column; extend that row or column outward to the grid edge.  
  _trick:_ Fifteen MaxPool+Where chains propagate the 2-row/col signal directionally; ReduceMin/ReduceMax find shape bbox; GreaterOrEqual+And masks valid extension range.  `[MaxPool,Where,ReduceMin,ReduceMax,And]`
- **task328** (cost 67093) — Two colored markers at distinct positions; draw 4 axis-aligned and diagonal rays outward from each, colored by marker color.  
  _trick:_ GatherND fetches both marker positions; comparison chains (Greater/Less/GreaterOrEqual) determine per-cell ray membership; Where selects color.  `[GatherND,Greater,Less,Where,Conv]`
- **task382** (cost 67838) — Columns of 8s in the top row shift left by one column per segment delimited by 2-markers on the right edge, stepping columns downward.  
  _trick:_ Gather selects column indices per segment; MatMul builds positional indicator masks; Pad/Concat assembles per-segment column strips into the full output.  `[Gather,MatMul,Reshape,ReduceSum,Pad]`
- **task281** (cost 70655) — Extend a bordered rectangle toward a lone 8-pixel marker; rectangle expands to touch the marker position.  
  _trick:_ ArgMax locates marker and rectangle edges; GreaterOrEqual/Less/And compute bounding boxes; Where selects expanded rectangle pixels.  `[ArgMax,GreaterOrEqual,And,Where,Gather]`
- **task379** (cost 71699) — Each nonzero point on one side of a dividing line of 8s draws a cross: vertical trail to the 8-line and a 3x3 halo where it meets the line.  
  _trick:_ MaxPool detects local neighborhood occupancy; multiple Conv kernels compute directional distances; cascaded Where composites the cross arms and halo onto the input.  `[MaxPool,Conv,Where,ReduceSum,Greater]`
- **task234** (cost 81703) — Locate each colored stripe object and nudge it to touch an adjacent stripe, preserving shape.  
  _trick:_ ReduceSum collapses rows/cols to find stripe extents; ReduceMin/ReduceMax bound each stripe; Where repositions stripe pixels; GreaterOrEqual/LessOrEqual test overlap.  `[ReduceSum,ReduceMin,ReduceMax,Where,GreaterOrEqual]`
- **task064** (cost 89767) — Isolated point connects to the nearest edge of a rectangular filled region with a straight horizontal or vertical line.  
  _trick:_ Eight MaxPool passes (4 directions x 2 sizes) detect rectangle edges and point alignment; And chains confirm axis; Where draws the connecting segment.  `[MaxPool,Conv,And,Greater,Where]`
- **task066** (cost 99734) — Two colored line segments act as endpoints; draw connecting lines between them routing around 8-obstacles.  
  _trick:_ Massive And/Or/LessOrEqual bounding-box chains (291 nodes) compute valid horizontal+vertical route segments; ScatterND writes path pixels.  `[LessOrEqual,And,Or,Where,ScatterND]`
- **task370** (cost 108282) — A colored marker cell fires a diagonal trail that extends to the grid boundary, replicating the marker's pattern of 0-holes at each diagonal step.  
  _trick:_ Gather+Clip+Reshape indexed offset chain emits up to 6 diagonal steps; Max accumulates each step; ReduceSum counts marker cells to set trail length; Pad outputs.  `[Gather,Clip,Reshape,Max,ReduceSum]`
- **task243** (cost 108967) — Fill all zero cells that are reachable (connected) from any existing zero boundary or interior region with value 1; nonzero cells stay.  
  _trick:_ Repeated MaxPool+Where cascade dilates nonzero regions to label connected zeros as 1; 28 Max ops merge per-step results without branching.  `[MaxPool,Max,Where,Greater,Concat]`
- **task383** (cost 127223) — Detect the pair of nonzero columns (or rows) already present in the grid by Conv; replicate that column pattern across the entire output.  
  _trick:_ Six Conv filters detect stripe positions and orientations; And/Or chains confirm paired stripes; Where fills detected column positions with the stripe color.  `[Conv,Greater,And,Or,Where]`
- **task173** (cost 175243) — Locate each isolated single-color anchor cell and stamp a learned pattern around it in-place.  
  _trick:_ Conv detects anchor positions; QLinearMatMul (15x) efficiently stamps quantized pattern templates at each anchor location; Where composites onto original grid.  `[Conv,QLinearMatMul,Where,Transpose,Reshape]`
- **task133** (cost 191455) — Each colored rectangle grows outward by its own size in all four directions, adding cross-shaped arms of the same color.  
  _trick:_ Conv+MaxPool detect bounding boxes; per-arm Gather/Reshape+GreaterOrEqual/LessOrEqual compute per-direction coordinate masks; And+Mul composites arms.  `[Conv,MaxPool,Gather,GreaterOrEqual,LessOrEqual]`
- **task158** (cost 191559) — Locate single marker pixel in large uniform grid; paint two cells of color 8 immediately to the right of the marker.  
  _trick:_ Conv detects marker neighborhood; ArgMax finds marker column; Sub computes offset; ConvTranspose stamps the two 8-cells at computed position via Mul-masked kernels.  `[Conv,ArgMax,Sub,ConvTranspose,Mul]`
- **task076** (cost 331514) — Detect L/T/cross shapes made of 4-cells; place repeating pattern of 1s and 3s along each arm of the shape, orthogonal to the arm.  
  _trick:_ Conv+ConvTranspose repeatedly detect arm direction and paint decoration; MaxPool+Where select arm pixels; Gather indexes into 4-element decoration sequences per arm type.  `[Conv,ConvTranspose,MaxPool,Gather,Where]`
- **task101** (cost 374431) — Stamp the cross-shaped template at each isolated 2x2 blob pair, oriented so arms point toward each blob.  
  _trick:_ Eight Conv kernels detect blob presence per direction; ConvTranspose x11 stamps oriented template arms; boolean logic merges all placements.  `[Conv,ConvTranspose,And,Or,OneHot]`
- **task285** (cost 425160) — Fill enclosed regions of a maze-like grid, propagating colors from seeds through corridors using directional neighbor checks.  
  _trick:_ Pad+Slice extracts 4-directional neighbors; iterative And/Or/Where gates flood-fill; MaxPool finds local region maxima; ScatterElements writes results back.  `[Pad,Slice,MaxPool,ScatterElements,Where]`
- **task018** (cost 476184) — Find isolated colored anchor pixels; build a cross/arm structure rooted at each anchor, merging overlapping arms.  
  _trick:_ MaxPool propagates reach from anchors; MatMul+OneHot compute bounding coordinates; ConvTranspose stamps cross arms at detected positions.  `[MaxPool,MatMul,OneHot,ConvTranspose,Pad]`
- **task117** (cost ?) — Reflect one colored shape through the anchor (second color) center symmetry, filling all four reflections.  
  _trick:_ 12 Equal+And chains locate each shape's bounding box; Gather+Where compose all four reflections onto the grid.  `[Equal,And,Gather,Where,Slice]`
- **task286** (cost ?) — Fill empty (0) cells reachable from a colored seed via corridors defined by 8 (wall), using alternating colors 1 and 4 as checkerboard.  
  _trick:_ Repeated MaxPool+Min chains propagate distance-parity from seed; Conv computes neighbor sum; Equal+Pad finalize checkerboard fill into open corridor cells.  `[MaxPool,Min,Conv,Gather,Pad]`

## rearrange_or_fill  (43 tasks)
- **task179** (cost 0) — Transpose the 2D grid (rows become columns, columns become rows).  
  _trick:_ Single zero-cost Transpose op with no initializers; the cheapest possible same-palette transform.  `[Transpose]`
- **task053** (cost 30) — Permute rows by a fixed cyclic shift: each row moves to the next position (row 0 goes to row 1, etc.).  
  _trick:_ Single Gather with a hardcoded 30-element index initializer implements the full row permutation in one op.  `[Gather]`
- **task385** (cost 30) — Mirror the bottom half of the grid (the filled rows) to the top half, producing a vertically symmetric output.  
  _trick:_ Single Gather with a precomputed index permutation (stored as init constant) reorders all rows in one op — no arithmetic, just index lookup.  `[Gather]`
- **task380** (cost 728) — Rotate the grid 90 degrees clockwise (transpose then flip), preserving the same palette.  
  _trick:_ Single Transpose permutes axes; Slice trims to shape; Pad restores original dims — three ops total, zero learned weights.  `[Slice,Transpose,Pad]`
- **task322** (cost 867) — Propagate each cell's nonzero value rightward and downward using cumulative max, filling zeros with the running max in both directions.  
  _trick:_ MaxPool with appropriate stride/padding computes running max; ReduceMax collapses to axis-aligned running max; Sub+Concat reconstruct the fully propagated grid.  `[MaxPool,ReduceMax,Sub,Concat,Pad]`
- **task181** (cost 1194) — Mirror the 8-shape to the opposite side of the grid based on the 4-shape's orientation/position.  
  _trick:_ Slice+Greater isolates each shape; And+Or logic on the 4-shape's pointing direction selects left or right reflection; Where+Gather writes the mirrored 8 pattern.  `[Slice,Greater,And,Or,Where]`
- **task356** (cost 5001) — Connect pairs of 8-valued anchor cells with a straight line of 8s along their shared row or column.  
  _trick:_ CumSum in both axes marks spans between pairs; And + Or of row/column masks selects exactly the connecting segment pixels.  `[CumSum,And,Or,Not,ReduceSum]`
- **task059** (cost 7287) — Grid divided into sections by lines of 5; consolidate all nonzero cells into the section with the most, filling it solid.  
  _trick:_ Conv counts nonzero cells per section; two MatMul ops compute section-wise argmax position; Mul+Add composites the solid-fill into the winning section.  `[Conv,MatMul,ReduceSum,Mul,Add]`
- **task045** (cost 7425) — Rows whose leftmost and rightmost cells are equal fill the entire row with that repeated value.  
  _trick:_ Slice extracts left/right columns; Cast+And checks equality; ReduceMax broadcasts the matching color; single Where fills the row.  `[Slice,Cast,And,ReduceMax,Where]`
- **task274** (cost 7944) — Each isolated unique-color dot has scattered same-color satellites; output places unique color at centroid with satellites in a compact plus.  
  _trick:_ MatMul-based cross-correlation with stored offset kernels locates centroid; Mul+ReduceSum scores each candidate; Sub+Concat assembles the plus pattern.  `[MatMul,Reshape,Mul,ReduceSum,Concat]`
- **task212** (cost 8330) — Row of 5s divides grid; above and below, color-2 cells extend toward color-1 cells column-wise filling empty rows.  
  _trick:_ CumSum builds per-column occupancy ranges; MaxPool detects anchor positions; Where selects fill color between 1 and 2 per row.  `[CumSum,MaxPool,Where,ReduceSum,Greater]`
- **task225** (cost 10190) — Reflect the 2x2 non-zero patch across grid center, placing corner values in diagonally opposite 2x2 blocks.  
  _trick:_ ArgMax on ReduceSum locates the patch; MatMul constructs bounding-box masks via Greater/Less/And; Gather extracts corner colors placed into reflected positions.  `[ArgMax,Gather,Greater,Less,MatMul]`
- **task190** (cost 11204) — Extend a shape's diagonal tail: the bottom-right tip of each object continues diagonally to the grid edge.  
  _trick:_ Conv detects tip cell (nonzero with no right/down neighbor); Or/And chain of 16 Slice+Pad ops propagates the tip diagonally; Where writes color.  `[Conv,Slice,Pad,Or,Where]`
- **task342** (cost 11613) — There is a 2x2 block of 8s; four singleton colors approach from each cardinal direction. Move each singleton to the adjacent corner of the 2x2 block.  
  _trick:_ Conv kernels locate the 2x2 anchor and singletons; ReduceSum+Less/Greater detect which quadrant each singleton belongs to; Where repositions each to the nearest 2x2 corner.  `[Conv,ReduceSum,Where,And,Less]`
- **task345** (cost 11716) — Each column with a 2 in the bottom row extends the 2 upward through the full column; 5 markers stay in place.  
  _trick:_ Repeated Slice+Cast+Mul+Sub+Pad+Add pipeline per column broadcasts the bottom-row 2 value upward; Concat assembles columns.  `[Slice,Mul,Sub,Pad,Add]`
- **task041** (cost 11769) — Fill each row of a diagonal/chevron shape horizontally from its leftmost to rightmost nonzero cell, making solid rows.  
  _trick:_ ArgMax finds leftmost and rightmost nonzero col per row; GreaterOrEqual+LessOrEqual+And creates a per-row fill mask; Not handles background rows.  `[ArgMax,GreaterOrEqual,LessOrEqual,And,Cast]`
- **task250** (cost 11940) — Attract scattered marker cells (5s) toward the nearest face of the 2x2 colored block, placing them adjacent to it.  
  _trick:_ Conv finds 2x2 block location; 48 And chains test each of 12 directional proximity conditions; Or accumulates valid snap positions; Where places markers.  `[Conv,And,Or,ReduceSum,Where]`
- **task217** (cost 12085) — Pattern occupies one 3x3 quadrant of a 9x9 grid; copy it reflected into the other three quadrants.  
  _trick:_ ReduceMax detects which quadrant is occupied; Reshape splits grid into 3x3 blocks; Not+And+Concat assemble reflected copies.  `[ReduceMax,Reshape,And,Not,Concat]`
- **task035** (cost 15363) — Copy the four lone-pixel border sentinels into the corresponding corners/edges of the large rectangle, replacing its corner cells.  
  _trick:_ ArgMax locates the rectangle's bounding box edges and sentinel positions; And/Or logic selects corners; Slice+Concat assembles patched output.  `[ArgMax,ReduceMax,And,Or,Slice]`
- **task361** (cost 15493) — Reflect isolated outlier pixels across the axes of the main cross/shape into symmetrically placed positions.  
  _trick:_ AveragePool + Conv detect shape center and outlier locations; MatMul computes reflected coordinates; Max merges original and reflected cells.  `[Conv,AveragePool,MatMul,Max,Where]`
- **task168** (cost 20403) — Each small cluster of nonzero cells gets a diagonal ray extended outward from its tip in the cluster's dominant direction.  
  _trick:_ 12 Conv kernels test 4 diagonal orientations; Mul+Or combines orientation votes; Greater thresholds direction; Where writes new ray pixels at computed diagonal offsets.  `[Conv,Mul,Greater,Or,Where]`
- **task037** (cost 24010) — Extend each nonzero pixel diagonally until it hits a grid edge, drawing a diagonal ray in each of the four diagonal directions.  
  _trick:_ Four Conv kernels (one per diagonal direction) detect points; Min clips overlapping rays; ReduceSum+Sub combines channels into final single-color output.  `[Conv,Min,ReduceSum,Sub,Concat]`
- **task333** (cost 24585) — A 2x2 block anchors the grid; each isolated colored cell shoots a ray toward the block along its row or column, stopping at the block edge.  
  _trick:_ Eight CumSum passes build running masks in 4 directions from the block; Where composites each color's ray onto the output.  `[CumSum,Less,Where,Mul,Equal]`
- **task240** (cost 24607) — Reflect isolated colored markers to their symmetric positions across the center of the 19x19 grid.  
  _trick:_ Conv detects marker positions; ScatterND writes reflected coordinates back; ReduceMax finds dominant color for placement.  `[Conv,ReduceMax,Equal,ScatterND]`
- **task189** (cost 24639) — Grid split into quadrants by 8-walls; corner region holds 2x2 color key; bottom-right quadrant holds 3-template; output stamps corner colors onto template.  
  _trick:_ 24 Slice+Cast ops extract each quadrant; Mul masks 3-template positions per corner color; Sum folds 4 channels into 6x6 output.  `[Slice,Cast,Mul,Sum,Where]`
- **task390** (cost 24691) — Reflect the pattern inside a rectangular 2-border outward: cells inside move to the symmetric position outside the border, interior is cleared.  
  _trick:_ ArgMax on row/column max locates the border corners; Gather fetches interior cell values; Where/Less/Greater map each interior position to its reflected exterior location.  `[ArgMax,Gather,Where,Less,Greater]`
- **task228** (cost 25086) — Move interior corner-cells of a bordered rectangle to positions just outside the border corners, clearing them from inside.  
  _trick:_ Conv detects border; ReduceSum+ArgMax locates box bounds; 19 Muls compute per-corner cell colors; Gather fetches values; output places them one step outside each corner.  `[Conv,Gather,Mul,ReduceSum,ArgMax]`
- **task270** (cost 25501) — Each rare-color dot surrounded by scattered same-color dots: output places rare color at center with same-color in cardinal cross.  
  _trick:_ MatMul with stored pattern kernels computes dot-product scores for each color's spatial layout; Mul+ReduceSum picks best center position.  `[MatMul,Reshape,Mul,ReduceSum,Sum]`
- **task343** (cost 27456) — Repeat a detected tile pattern rightward to fill the full row width of the grid.  
  _trick:_ Conv detects tile period; Gather extracts one tile period; repeated Mul+Sub+And checks fill positions; Sum+OneHot+Pad writes repeated tile across columns.  `[Conv,Gather,Mul,OneHot,Pad]`
- **task128** (cost 28853) — Shift each colored rectangle vertically so it is centered on the row midpoint of the grid, clearing its original position.  
  _trick:_ ReduceSum computes per-object area/centroid; Sub+Abs finds offset; Pad repositions the slice without explicit loop.  `[ReduceSum,Slice,Sub,Abs,Pad]`
- **task020** (cost 28998) — Complete 4-fold reflective symmetry of a sparse cross/diamond pattern by mirroring missing corner cells.  
  _trick:_ ArgMax locates pattern bounding box; Gather+Sub+Abs+Clip compute reflected index offsets; second Gather fills symmetric positions.  `[ArgMax,Gather,Sub,Clip,Pad]`
- **task154** (cost 30542) — Move floating 5-shapes outside the 2-border rectangle to their mirror positions inside the rectangle's interior.  
  _trick:_ OneHot encodes row/col indices of 5s; MatMul computes displacement to bring each 5 inside box; Sub repositions; Conv blends result.  `[OneHot,MatMul,Sub,Where,Conv]`
- **task044** (cost 43947) — Colored blobs outside 5-bordered rectangles are relocated into the interior of the nearest matching rectangle.  
  _trick:_ CumSum + MaxPool flood-fills rectangle interiors; ScatterND writes blobs into computed target positions; Gather+Equal match blob to correct rectangle.  `[CumSum,MaxPool,ScatterND,Where,Gather]`
- **task089** (cost 46154) — For each isolated marker cell, stamp the reference shape (from a template object) centered on that marker position.  
  _trick:_ Seven Conv+Gather pipeline blocks each detect one template instance; MaxPool locates isolated markers; Pad+Concat assembles stamped output.  `[Conv,Gather,MaxPool,Concat,Pad]`
- **task182** (cost 47587) — Detect which shape fits inside which rectangular frame and move it there; output shows correct placement.  
  _trick:_ Conv+Clip detects frame interiors; Equal+And chain (41 And, 32 Equal) matches shape variants to frames; ConvTranspose stamps shapes at target positions; Or merges results.  `[Equal,And,Conv,ConvTranspose,Or]`
- **task033** (cost 55161) — Mirror each row's nonzero pattern from left of each vertical divider line into the right region, reflecting across the divider.  
  _trick:_ Multiple Gather ops index into row values using precomputed reflection offsets; Where selects between original and reflected value.  `[Gather,ReduceSum,Where,Mul,Sub]`
- **task165** (cost 66654) — Locate a single isolated marker pixel in a large grid and leave it in place; blank grids pass through unchanged.  
  _trick:_ Conv detects isolated nonzero pixels; MatMul+ReduceMax identifies marker location; Where preserves only the isolated pixel, zeroing any cluster members.  `[Conv,MatMul,ReduceMax,Greater,Where]`
- **task191** (cost 67994) — Locate a horizontal bar and scattered anchor dots; reflect or align the bar relative to anchors; output corrects misaligned segments.  
  _trick:_ ArgMax+ReduceMax find bar bounding box; Conv+ConvTranspose detect and reconstruct aligned bar; Where+Equal composites corrected output.  `[ArgMax,Conv,ConvTranspose,Where,Concat]`
- **task363** (cost 87112) — Place color-2 at every zero cell that is diagonally adjacent to a 5-cell but not orthogonally adjacent to any 5-cell.  
  _trick:_ Six Conv kernels separately detect diagonal vs orthogonal 5-neighbors; And/Not/Or logic selects pure-diagonal-neighbor zeros for 2-fill.  `[Conv,And,Not,Or,ConvTranspose]`
- **task208** (cost 88044) — Grid of background color 0/1 with rare color-8 or color-4 markers; copy the grid unchanged (identity or near-identity with marker-based region labeling).  
  _trick:_ AveragePool (x15)+Equal+And classify neighborhoods; ConvTranspose (x15) upsamples back; Sum merges all channels; Where selects final value. Output equals input in examples.  `[AveragePool,ConvTranspose,Equal,And,Where]`
- **task025** (cost 98377) — Keep full-span colored lines; relocate stray isolated pixels of the same color to align adjacent to their matching full line.  
  _trick:_ MatMul detects full-row/col coverage; Mul masks isolated pixels; Pad+Slice repositions them next to the nearest full line.  `[MatMul,Mul,ReduceSum,Pad,Slice]`
- **task005** (cost 117225) — Detect colored objects in a large grid and sort/relocate them to canonical positions.  
  _trick:_ Conv chain detects each object's bounding signal; ReduceMax+And chains per object localize it; Gather+Transpose reorder output rows.  `[Conv,ReduceMax,And,Or,Transpose]`
- **task054** (cost 150548) — Mark the center cell of each colored horizontal span with color 2, leaving the rest unchanged.  
  _trick:_ CumSum computes running position within each span; MaxPool finds span extents; Gather+Equal pinpoint midpoint cells; Where writes color 2.  `[CumSum,MaxPool,Gather,Equal,Where]`

## recolor  (36 tasks)
- **task016** (cost 10) — Remap every cell color via fixed lookup: e.g. 3->4, 1->5, 2->6, 8->9.  
  _trick:_ Single Gather on a length-10 palette LUT recolors entire grid in one op; zero constants otherwise.  `[Gather]`
- **task276** (cost 10) — Remap one color value to another across the entire grid using a fixed palette lookup table.  
  _trick:_ Single Gather on a 10-element LUT indexes every cell value at once; whole transform in one op with no conditionals.  `[Gather]`
- **task309** (cost 10) — Replace color 7 with color 5; all other colors unchanged.  
  _trick:_ Single Gather on a 10-element palette LUT maps every pixel in one op; no Where needed.  `[Gather]`
- **task337** (cost 10) — Swap color 5 and color 8 everywhere; all other colors unchanged.  
  _trick:_ Single Gather with a 10-element LUT remaps the full color space; index is pixel value, output is remapped color.  `[Gather]`
- **task261** (cost 200) — Shift every nonzero cell one step diagonally down-right (color 8 moves to become color 2 at offset +1,+1).  
  _trick:_ Single Conv with a 1-element kernel at offset position shifts and recolors in one pass; zero init_elems overhead.  `[Conv]`
- **task186** (cost 360) — Each nonzero cell shifts one row upward and recolors to 2; original row becomes zero.  
  _trick:_ Slice reads row index of nonzero; Sub decrements row; Gather fetches value; Unsqueeze+Concat reconstruct 3x3 with shifted position.  `[Slice,ReduceSum,Sub,Gather,Concat]`
- **task272** (cost 460) — Recolor cells with color 2 that are isolated (no same-color neighbors) to color 1; keep connected 2-cells unchanged.  
  _trick:_ Single Conv with a 460-element neighborhood kernel encodes the full neighbor-count LUT; one op classifies all cells without any Where/Equal.  `[Conv]`
- **task167** (cost 685) — Replace all cell values with 0 and 5, placing 5s on the main diagonal if one color dominates, anti-diagonal otherwise.  
  _trick:_ ReduceSum counts each color; Greater picks majority; Sub selects diagonal index offset; single Gather on a precomputed 294-element diagonal-pattern LUT outputs the result.  `[ReduceSum,Greater,Sub,Gather]`
- **task127** (cost 900) — Fill each 3-wide column-section between dividers (color 5) uniformly with 5+center_value, preserving dividers.  
  _trick:_ Single 30x30 Conv kernel stores the per-region recolor LUT; no explicit Where or per-cell branching needed.  `[Conv]`
- **task266** (cost 910) — Map a single nonzero cell to up to four neighbors at fixed relative offsets with distinct colors per offset direction.  
  _trick:_ Single Conv with a multi-channel kernel encodes all four directional neighbor color mappings simultaneously; large init (910 bytes) stores the full position-to-color LUT.  `[Conv]`
- **task283** (cost 910) — Recolor each contiguous rectangle of 5s: border cells become 4, corner cells become 1, interior becomes 2.  
  _trick:_ Single Conv with a position-sensitive kernel encodes border distance via neighbor counts; outputs the layered recoloring in one pass.  `[Conv]`
- **task344** (cost 910) — Where color 3 and color 2 are orthogonally adjacent, replace both with color 8; isolated 2 or 3 stay or are cleared.  
  _trick:_ Single Conv with a large weight kernel (910 init_elems) detects adjacent 3+2 pairs and writes 8 at that location in one pass.  `[Conv]`
- **task267** (cost 1207) — Replace all foreground color cells with the single corner-pixel color; clear the corner pixel.  
  _trick:_ Slice extracts corner pixel value; Mul broadcasts it over the foreground mask built by Equal; no Where needed.  `[Slice,Equal,Mul,Sub]`
- **task052** (cost 1228) — Replace every row with a uniform color: the row's most-frequent value becomes 5, all others become 0.  
  _trick:_ ReduceSum counts per-color occurrences; ReduceMax finds row maximum; Equal identifies winning color; Mul broadcasts 5 across matching rows.  `[ReduceSum,ReduceMax,Equal,Mul,Where]`
- **task229** (cost 1409) — Replace all cells not matching the dominant color with 5.  
  _trick:_ ArgMax on ReduceSum finds the mode color; Equal mask identifies non-dominant cells; single Where replaces them with constant 5.  `[ReduceSum,ArgMax,Equal,Where,Mul]`
- **task389** (cost 1898) — Replace the minority color with 0 and keep the majority color, effectively zeroing out the less-frequent of two colors.  
  _trick:_ ArgMax on flattened color histogram picks majority color index; OneHot encodes it; Conv/Mul broadcast the mask; Where or Mul zeros minority cells.  `[ArgMax,OneHot,Mul,Conv,Reshape]`
- **task262** (cost 3770) — Recolor each row uniformly: assign a distinct color per row based on the column position of the nonzero cell.  
  _trick:_ ArgMax finds the nonzero column per row; Gather maps column index to color via LUT; Expand broadcasts single color across full row; OneHot not needed for palette.  `[ArgMax,Gather,Expand,OneHot,Pad]`
- **task010** (cost 5015) — Recolor each vertical bar of color-5 by its height rank: tallest=1, next=2, etc.  
  _trick:_ ReduceSum counts each column's nonzero cells; Greater+Cast chains rank columns by count; Sub assigns rank index as output color.  `[ReduceSum,Greater,Cast,Sum,Sub]`
- **task312** (cost 5706) — Replace every cell of color 5 with the value from the leftmost column of that row; zeros and other non-5 colors stay unchanged.  
  _trick:_ Slice extracts col-0 as a row-label vector; Greater detects 5s; Where swaps 5-cells with the broadcast row label.  `[Slice,Greater,Where]`
- **task357** (cost 6572) — Fill the grid with a diagonal checkerboard of colors 1 and 8, period determined by grid width.  
  _trick:_ Floor(Div) on coordinate arithmetic computes diagonal stripe parity; And gates produce two complementary masks for the two colors.  `[Div,Floor,Sub,And,Concat]`
- **task369** (cost 7329) — Each 0-cell is recolored 1, 2, or 3 based on count of 0-neighbors (corners, edges, or isolated) using a neighborhood convolution.  
  _trick:_ Two Conv ops compute neighbor sums; Sub+Relu chain thresholds into 3 buckets; Mul+Sum assembles final color value without any Where or Gather.  `[Conv,Sub,Relu,Mul,Sum]`
- **task254** (cost 7956) — Recolor columns of 5s: the tallest column becomes 1, the shortest becomes 2, others remain 0.  
  _trick:_ Slice extracts each column; Sub/Relu/Min computes clamped height differences; Mul masks produce per-column color; Sum merges into output with no Gather LUT.  `[Slice,ReduceSum,Sub,Relu,Mul]`
- **task277** (cost 12913) — Multiple closed rectangular 8-bordered shapes: recolor the larger shape(s) to 1 and smaller shape(s) to 2.  
  _trick:_ MaxPool chains dilate each shape inward to count interior area; ReduceMin+Equal classifies size; Expand+Mul writes the per-shape color.  `[MaxPool,ReduceMin,Equal,Expand,Mul]`
- **task374** (cost 13041) — Each vertical bar of 5s is recolored by its height rank: tallest bar gets color 1, next gets color 4, shortest gets color 2.  
  _trick:_ 8x MaxPool measures each bar's extent (height); ScatterND records bar positions; Gather+ReduceMax/ReduceMin rank heights; Where selects color per rank. No sort op needed.  `[MaxPool,ScatterND,Gather,Where,ReduceMax]`
- **task354** (cost 17007) — Recolor each connected rectangular blob of 5s with the nearest single-pixel color marker from the top row.  
  _trick:_ Four MaxPool passes at different scales propagate marker colors spatially; Mul gates each blob region; Or merges recolored blobs back.  `[MaxPool,Mul,Greater,Or,Gather]`
- **task330** (cost 17737) — Recolor each connected blob of 5s: larger blobs become 2, smaller blobs become 1, background stays 0.  
  _trick:_ Four MaxPool passes at different scales measure blob extent; ScatterND writes color decisions; Gather does LUT recolor in one op.  `[MaxPool,ScatterND,Gather,Where,Equal]`
- **task169** (cost 18816) — Recolor each connected blob of 5s with a distinct color (1, 2, or 3) based on blob identity.  
  _trick:_ 27 stacked Conv+Relu+ConvTranspose towers compute per-blob flooding; Sum+Min aggregates labels into a final recoloring map.  `[Conv,Relu,ConvTranspose,Sum,Min]`
- **task062** (cost 26096) — Two colored line segments forming a cross; background becomes 3, minor-color arm replaced by mirror of major-color arm.  
  _trick:_ Two Conv ops detect horizontal/vertical extents; MatMul+Transpose compute reflected arm positions; Relu/Sub clip directionality; Max merges arms.  `[Conv,MatMul,Transpose,Relu,ReduceMax]`
- **task279** (cost 26330) — Multiple 1-bordered shapes on background 9: recolor the smaller closed shapes to 8, leaving the largest shape as 1.  
  _trick:_ Chained MaxPool (15 pools) dilates each shape's footprint; size comparison via Or+Cast selects which shape is largest; Where writes 8 vs 1.  `[MaxPool,Where,Or,Cast,Concat]`
- **task392** (cost 30794) — Detect the spiral/staircase path of color 1 or 8; unroll it into a full-grid spiral pattern, filling 0-cells with color 5.  
  _trick:_ MatMul on flattened input against stored spiral index table identifies the turn sequence; Slice extracts per-arm segments; Mul composites arms; Concat builds output.  `[Slice,MatMul,Mul,ArgMax,Concat]`
- **task338** (cost 45016) — Replace each solid-border rectangle of color 2 with its hollow interior region filled with color 3, erasing the border.  
  _trick:_ Chained MaxPool dilations detect interior of closed rectangle; Where chain writes 3 inside, 0 on border; Concat assembles final grid.  `[MaxPool,Where,ReduceSum,Cast,Concat]`
- **task023** (cost 72612) — Recolor a monochromatic blob: interior cells (>=3 neighbors) stay color-8; boundary cells (<3 neighbors) become color-2.  
  _trick:_ Repeated Conv counts same-color neighbors per cell; Greater/Less thresholds classify interior vs boundary; Cast+Mul assigns new colors.  `[Conv,Greater,Less,Mul,Cast]`
- **task157** (cost 74528) — Grid divided by 5-lines into quadrants; rotate each quadrant so its non-zero values migrate toward the nearest corner of the grid.  
  _trick:_ MaxPool+Where detects quadrant boundaries; hundreds of Equal/And/Where ops classify each cell's quadrant and apply per-quadrant rotation offsets via Gather index arithmetic.  `[MaxPool,Equal,And,Where,Gather]`
- **task364** (cost 76538) — Recolor each closed rectangular loop of 3s with a distinct color (1, 2, 6, ...) based on its size or position.  
  _trick:_ MaxPool flood-fills interiors; ScatterND writes per-component color; Gather + Where assigns colors; Equal+And classifies loops by enclosed area.  `[MaxPool,ScatterND,Where,Equal,Gather]`
- **task187** (cost 84612) — Replace all background zeros with color 3; retain existing nonzero foreground cells unchanged.  
  _trick:_ 14 MaxPool+Greater ops detect any nonzero neighbor presence; Or/And chain confirms cell is background; Cast maps bool mask to 3 via Concat.  `[MaxPool,Greater,Or,And,Cast]`
- **task198** (cost 87631) — Grid divided into rectangular cells by a color-8/1 grid line; fill each cell with color 3 or 4 based on which cell contains a special marker.  
  _trick:_ MaxPool (x5) propagates region identity; Slice (x9) extracts sub-regions; Concat assembles recolored output. No per-pixel branching.  `[MaxPool,Slice,Concat,ReduceMax,Mul]`

## clear_colors  (22 tasks)
- **task129** (cost 466) — Fill the entire grid with the single most-frequent color.  
  _trick:_ ReduceSum counts occurrences; ArgMax selects dominant color index; OneHot+Expand broadcasts the scalar to full grid.  `[ReduceSum,ArgMax,OneHot,Expand]`
- **task214** (cost 1395) — Input has one filled 3x3 block left of separators; fill two blank sections with 180-degree and 90-degree rotations of that block.  
  _trick:_ GridSample encodes rotation coordinate maps as constants; Pad places rotated blocks into empty sections in one pass.  `[GridSample,Pad]`
- **task040** (cost 7868) — Replace each noise pixel (color 3) with the color of the nearest border stripe (top, bottom, left, or right solid line).  
  _trick:_ ArgMax finds which border stripe is dominant; four Slice+ReduceMax/ReduceMin pairs measure proximity to each border; Where selects nearest stripe color.  `[Slice,ArgMax,ReduceMax,ReduceMin,Where]`
- **task329** (cost 10260) — Keep only cells belonging to the single most-populated column; zero out all other cells.  
  _trick:_ ReduceSum finds per-column counts; ReduceMax+Sub+Relu isolates the max column; Mul broadcast-masks non-winning columns to zero.  `[ReduceSum,ReduceMax,Sub,Relu,Mul]`
- **task362** (cost 11939) — Move the cross formed by the dominant color to touch the corner closest to the noise pixels, removing the noise.  
  _trick:_ ArgMax finds cross row/column and noise cluster centroid; Sub+Equal reposition the cross; ReduceMax computes new intersection; Where clears noise.  `[ArgMax,ReduceMax,Equal,Where,Sub]`
- **task260** (cost 12273) — Remove a filled triangle of color 5, keeping only the diagonal line (color 7 or 9) and extending it across the grid.  
  _trick:_ ReduceMax detects diagonal color; Equal/And/Or identify diagonal vs fill pixels; Where zeroes the triangle fill and mirrors diagonal extension.  `[ReduceMax,Equal,And,Or,Where]`
- **task068** (cost 12589) — Find the lone isolated non-background colored cell; output it centered in a 3x3 box of color 2, rest zeroed.  
  _trick:_ Conv counts neighborhood nonzero; Relu+Sub chains isolate the single unique cell; Slice extracts its position; Concat assembles 3x3 output patch.  `[Conv,ReduceSum,Relu,Sub,Concat]`
- **task093** (cost 15458) — Each scattered dot near the solid bar is projected onto the bar edge; dots are removed and the bar gains extensions at those columns/rows.  
  _trick:_ MaxPool dilates dot positions; Conv counts neighborhood dots per bar-adjacent cell; LessOrEqual thresholds cap count; Or merges bar + projection masks.  `[MaxPool,Conv,ReduceSum,LessOrEqual,And]`
- **task061** (cost 17928) — Periodic color sequence with a zeroed-out gap; restore gap by continuing the repeating pattern via modular indexing.  
  _trick:_ ReduceMax finds sequence period; Mod maps each column to cycle position; Equal selects the correct color value for each position.  `[ReduceMax,Mul,Mod,Equal,Cast]`
- **task011** (cost 19405) — Grid is divided by color-5 lines into 3x3 cells; fill each cell uniformly with its plurality (most common) non-5 color.  
  _trick:_ Conv aggregates each cell; Mul+ReduceSum scores each candidate color per cell; Concat assembles winners; ConvTranspose broadcasts uniform fill.  `[Conv,Mul,ReduceSum,Concat,ConvTranspose]`
- **task143** (cost 19441) — Replace the smallest-area colored object with color 5 (the cross/divider color); all other objects unchanged.  
  _trick:_ Conv counts per-object area; ReduceSum+Greater+Equal selects minimum-area object; Where substitutes color 5 for that region only.  `[Conv,ReduceSum,Equal,Where,Gather]`
- **task359** (cost 20542) — Remove noise pixels that differ from their column's dominant color, replacing them with the majority color of that column.  
  _trick:_ ReduceSum counts per-color per-column frequency; ArgMax finds dominant color per column; Where replaces minority pixels; Equal reconstructs clean grid.  `[ReduceSum,ArgMax,ReduceMax,Where,Equal]`
- **task163** (cost 23949) — Grid divided into 3x3 quadrants by rows/cols of 5s; keep only the quadrant with fewest unique non-zero values, zero all others.  
  _trick:_ Two MatMul ops compute per-quadrant cell counts via coordinate masks; Reshape+Greater+Less+And isolates winning quadrant; Where zeroes losing quadrants.  `[MatMul,Reshape,Greater,Less,Where]`
- **task368** (cost 30032) — Find a multi-color template object (non-zero, non-5 region); replace every 5-filled rectangle with a copy of the template at that location.  
  _trick:_ ArgMax finds template bounding box; Slice extracts template; MatMul+Transpose stamps it onto each 5-region detected by row/col ReduceSum; Pad finalizes output.  `[ArgMax,Slice,MatMul,Mul,Pad]`
- **task034** (cost 39442) — Remove the marker color (2), then diagonally extend the remaining shape's footprint one step per row toward the right edge.  
  _trick:_ Conv detects shape extent; Clip+Sub computes diagonal offset per row; Mul masks diagonal band; Concat builds output without marker color.  `[Conv,Relu,Clip,ReduceSum,Mul]`
- **task222** (cost 40491) — Keep only the largest solid rectangular block of uniform color; zero out all scattered noise pixels.  
  _trick:_ Two Conv passes detect solid rectangle via uniform-neighborhood scoring; Relu gates out partial matches; second Conv confirms full rectangle.  `[Conv,Relu,Slice,Cast,Pad]`
- **task340** (cost 49142) — Cells that match a border color but are inside the border move to touch their border wall; others cleared.  
  _trick:_ ReduceSum+Equal detect which stray interior pixels match each border color; ArgMax picks dominant axis; Where+OneHot+Pad repositions each pixel to its wall.  `[ReduceSum,Equal,ArgMax,Where,OneHot]`
- **task192** (cost 51968) — Rectangular blobs of one color contain noise pixels of another color; remove noise, restoring solid rectangles.  
  _trick:_ Conv detects blob interior; ConvTranspose fills blob bounding box; ArgMax selects blob color; Equal+Mul zeros noise pixels within blob region.  `[Conv,ConvTranspose,ArgMax,Equal,Cast]`
- **task161** (cost 60175) — Keep only the single rarest-color pixel cluster; zero all other colors.  
  _trick:_ MatMul of flattened one-hot encodes color frequencies; Less finds minimum count; Greater masks cells matching rarest color; result zeroes all others.  `[ReduceSum,MatMul,Less,Greater,Mul]`
- **task069** (cost 70246) — Replace each 2x2 block of color 8 with the 2x2 key pattern of distinct colors found elsewhere in the grid.  
  _trick:_ Conv locates 8-blocks; Gather+Mul chains (176 Mul ops) compute per-block offsets; OneHot selects template; ReduceSum accumulates replacements.  `[Gather,Mul,ReduceSum,OneHot,Where]`
- **task110** (cost 100383) — Detect the repeating tile period in a large noisy grid and reconstruct it by filling each cell with the majority-vote tile value.  
  _trick:_ Gather+Equal+ReduceSum chains vote across all tile-phase copies per cell; Sum aggregates votes; Where selects the winning color per position.  `[Gather,Equal,ReduceSum,Sum,Where]`
- **task071** (cost 106813) — Remove a rectangular color-1 blob; keep the color-6 border shape; erase color-3 rectangle too.  
  _trick:_ ArgMax+Sub chains locate bounding boxes of each colored region; MatMul+OneHot masks cells; multiple Reshape/Concat assemble final output by zeroing intruding blobs.  `[ArgMax,MatMul,OneHot,ReduceMax,Sub]`

## scale_or_tile  (20 tasks)
- **task307** (cost 40) — Scale every cell 2x in both dimensions: each input pixel becomes a 2x2 block in the output.  
  _trick:_ Single ConvTranspose with stride=2 and identity-style kernel achieves nearest-neighbor 2x upscale in one op, zero extra params.  `[ConvTranspose]`
- **task223** (cost 90) — Scale each cell of the 3x3 input to a 3x3 block, producing a 9x9 output (nearest-neighbor 3x upscale).  
  _trick:_ Single ConvTranspose with stride=3 and identity-per-channel weights upscales each pixel to a 3x3 block in one op.  `[ConvTranspose]`
- **task106** (cost 1164) — Scale input 2x and tile it with horizontal mirror: output is [grid | flipped_grid] stacked vertically mirrored similarly.  
  _trick:_ ArgMax identifies dominant color for orientation; GatherElements applies precomputed flip-index map; Equal+Where handle color assignment per cell.  `[ArgMax,GatherElements,Equal,Where,Reshape]`
- **task142** (cost 1521) — Scale 3x3 input to 6x6 by reflecting it both horizontally and vertically to form 4-way mirror symmetry.  
  _trick:_ Single GridSample with precomputed mirror coordinate grid performs the 4-way reflect in one resampling op; Pad handles boundary.  `[GridSample,Pad]`
- **task152** (cost 1521) — Scale 3x3 input to 6x6 by reflecting it both horizontally and vertically to form 4-way mirror symmetry.  
  _trick:_ Single GridSample with precomputed mirror coordinate grid performs the 4-way reflect in one resampling op; Pad handles boundary.  `[GridSample,Pad]`
- **task194** (cost 1521) — Scale 3x3 to 6x6 by tiling input and its point-reflection in a 2x2 arrangement.  
  _trick:_ Single GridSample with precomputed (6,6,2) coordinate grid samples both normal and 180-degree-rotated copies in one op.  `[GridSample,Pad]`
- **task083** (cost 1800) — Scale grid 2x and tile it 2x2: each 2x-scaled copy is mirrored horizontally to form the right half, and vertically for the bottom half.  
  _trick:_ Single GridSample with a 1800-element coordinate LUT samples input at remapped coords for the 2x-tiled-and-mirrored output in one op.  `[GridSample]`
- **task108** (cost 1800) — Scale 10x10 to 20x20: each nonzero cell at (r,c) fills a 2x2 block at (2r,2c) in the output.  
  _trick:_ Single GridSample op with a precomputed (1800-elem) coordinate grid performs the entire nearest-neighbor 2x upscale in one shot.  `[GridSample]`
- **task001** (cost 2690) — Tile input 3x3; each tile is masked to zero where the corresponding source cell is zero.  
  _trick:_ Tile expands grid 3x, then Gather+Where masks each tile block by the source pixel value; ReduceMax collapses to a binary mask.  `[Tile,Gather,ReduceMax,Where,Or]`
- **task315** (cost 3387) — Scale 3x3 input to 9x9; place original patch at position determined by the location of the nonzero corner cell, rest is zeros.  
  _trick:_ ConvTranspose upscales; ReduceSum+Sub locate the dominant nonzero corner; Pad positions the patch; Tile+Mul zeros the remainder.  `[ConvTranspose,ReduceSum,Sub,Pad,Tile]`
- **task104** (cost 3682) — Scale 3x3 to 9x9: each nonzero non-2 cell becomes a 3x3 block of the dominant color; cell with value 2 is dropped.  
  _trick:_ ReduceMax extracts dominant color; eight Mul ops build per-cell block contributions; Sum merges; Concat+Pad assemble the 9x9 output.  `[ReduceMax,Mul,Sum,Concat,Pad]`
- **task123** (cost 4103) — Tile a 4x4 sub-pattern from the input 2x2 times, filling a 10x10 output.  
  _trick:_ ReduceSum identifies the non-zero quadrant; Gather on precomputed row/col index table maps each output cell to its source.  `[Gather,ReduceSum,Where,Concat,Slice]`
- **task388** (cost 6468) — Scale grid 2x; each nonzero cell expands to 2x2 block; cells neighboring nonzero (in original) that are 0 become color 8 in the scaled output.  
  _trick:_ Conv detects adjacency to nonzero cells; GreaterOrEqual thresholds neighbor count; 19 Pad ops build offset copies; Where selects 8 vs original color per position.  `[Conv,GreaterOrEqual,Pad,Where,Equal]`
- **task327** (cost 7538) — 3x3 input scaled 2x; each column of nonzero values is shifted one row down per column step, creating a staircase diagonal band.  
  _trick:_ Eight Pads create offset copies of each column-slice; three Sum ops accumulate shifted bands; ReduceMax merges overlaps.  `[Pad,Sum,ReduceMax,Slice,Mul]`
- **task269** (cost 8602) — Scale each nonzero cell to an NxN block where N equals the count of nonzero cells in the input.  
  _trick:_ ReduceSum counts nonzero cells to determine scale N; Div+Floor maps output coordinates back to input cell; Slice selects the block color.  `[ReduceSum,Div,Floor,Slice,Where]`
- **task304** (cost 10279) — Place 3x3 input on diagonal blocks of 9x9 output: each cell (i,j) of input places a 3x3 copy at block (i,j) if on diagonal, else zeros.  
  _trick:_ Four MatMuls build outer-product block placement; Sign+Sub generates diagonal selector mask; Mul zeros off-diagonal blocks cheaply.  `[MatMul,Sign,Mul,Sub,Cast]`
- **task289** (cost 22462) — Scale each cell 2x2, then conditionally swap rows and columns based on the count of nonzero cells in the input.  
  _trick:_ MatMul performs the 2x-scaling via outer-product expansion; Transpose swaps axes; And/Less/Greater gates select orientation by nonzero count.  `[MatMul,Transpose,Reshape,Greater,And]`
- **task019** (cost 38458) — Scale grid 2x; fill zero cells with color-8 wherever their row and column are entirely zero in the original.  
  _trick:_ ReduceSum detects all-zero rows and cols; broadcast Mul of row-mask x col-mask creates checkerboard of 8s; Conv+Where blends with scaled input.  `[ReduceSum,Mul,Conv,Where,Pad]`
- **task221** (cost 43407) — Tile the 3x3 input N times horizontally in the top rows, where N equals the count of nonzero cells in the input.  
  _trick:_ ConvTranspose upscales input 3x; ReduceSum counts nonzero cells to set tile count; Sub+Less+And mask out excess tiles.  `[ConvTranspose,ReduceSum,Equal,Where,Concat]`
- **task107** (cost 72651) — Scale input by block-size N: each color region expands N-fold; zero regions get diagonal stripes of color 2 at corners.  
  _trick:_ Gather reads per-row/col block sizes; Where chains place diagonal-2 markers at corner offsets; Sub+Mul compute scaled block boundaries per cell.  `[Gather,Where,Less,Sub,Mul]`

## expand  (15 tasks)
- **task116** (cost 30) — Vertically flip the input and concatenate original below, doubling row count.  
  _trick:_ Single Gather with a 30-element hardcoded index array [reversed_rows + original_rows] does the full transform.  `[Gather]`
- **task164** (cost 30) — Mirror input horizontally and append as right half, producing double-width output with left-right symmetry.  
  _trick:_ Single Gather with a precomputed column-index constant [0,1,2,2,1,0] reindexes columns in one op; no Concat or Flip needed.  `[Gather]`
- **task210** (cost 30) — 3x3 input tiled vertically to 6x3 by appending the input rows in reverse order below.  
  _trick:_ Single Gather with a hardcoded 6-element index array [0,1,2,2,1,0] selects and reverses rows; entire transform is one op on a (6,) constant.  `[Gather]`
- **task249** (cost 792) — Tile the input grid exactly twice horizontally (double the width), keeping the same height.  
  _trick:_ ReduceMax+ReduceSum infer grid bounds; single Gather with doubled index array replicates columns; Clip handles boundary.  `[ReduceMax,ReduceSum,Gather,Clip,Where]`
- **task317** (cost 900) — Replace each nonzero (5) cell with a filled 3x3 block of 1s centered on that cell; background stays 0.  
  _trick:_ Single Conv with a 900-element all-ones 3x3 kernel (one output channel per input cell) stamps a 3x3 footprint at every nonzero location in one pass.  `[Conv]`
- **task003** (cost 1190) — Detect repeating 3-row unit in a 6-row input, append one extra unit, recolor 1 to 2.  
  _trick:_ ReduceSum+Less identifies the period; Sub+Mul+Sum reconstructs the repeating tile; Where recolors; Concat appends the extra block.  `[ReduceSum,Less,Mul,Concat,Where]`
- **task114** (cost 1249) — Scale input 2x and pad outer border with zeros, doubling each cell into a 2x2 block.  
  _trick:_ ArgMax finds input extents; GatherElements replicates cells 2x; three Where ops zero the border corners.  `[GatherElements,Where,ArgMax,Pad,Concat]`
- **task211** (cost 1521) — Scale input 3x vertically and 2x horizontally, mirroring columns left-right in each row copy.  
  _trick:_ GridSample remaps coordinates for mirror-tile in one shot; Pad fills border; zero constants encode the coordinate LUT.  `[GridSample,Pad]`
- **task376** (cost 1539) — Each input row encodes a period (non-zero spacing); output repeats the input rows, expanding row-count based on row period derived from column nonzero counts.  
  _trick:_ ReduceSum counts nonzero per row; Greater thresholds; Cast to index; two Gathers index a large precomputed LUT (901 elements) to select output rows. No tiling ops.  `[ReduceSum,Greater,Cast,Gather]`
- **task124** (cost 10873) — Extrapolate a staircase pattern of 1s downward-right until the grid is filled to 10 rows.  
  _trick:_ Conv detects the step direction; 6 Gather+Sub+Mul+ReduceSum+Less chains each predict one more step's position.  `[Conv,Gather,Sub,Mul,Less]`
- **task295** (cost 12190) — Expand 1-row input into N rows: row i has (initial_count + i) leading nonzero values, growing a staircase.  
  _trick:_ Conv counts leading nonzeros; Less/Where cascade builds cumulative mask per row; Mul+Sum assembles staircase without explicit loop.  `[Conv,ReduceSum,Less,Where,Mul]`
- **task012** (cost 12631) — Each cross marker (4-arm color A, center color B) expands: arms extend 2 cells and diagonals get color B.  
  _trick:_ Multiple Conv kernels detect cross center, extend arms, and fill diagonals; Max merges channels; Equal/Where composites onto original.  `[Conv,Greater,Where,Mul,Max]`
- **task398** (cost 20640) — Place non-zero input values on the anti-diagonal of an NxN output, offset by their input column index.  
  _trick:_ Large precomputed Gather LUT (1006 elems) maps flattened input positions to anti-diagonal output coordinates; And-masks clip per nonzero value.  `[Gather,Less,And,Cast,ReduceSum]`
- **task231** (cost 33214) — Double grid width by extending the single non-zero row's repeating pattern to fill the wider canvas.  
  _trick:_ Gather extracts the patterned row; Less+Abs+ReduceMax detects period; Mul+Where tiles the row pattern to double width while zero rows stay zero.  `[Gather,Less,Abs,Where,Mul]`
- **task275** (cost 51231) — Each nonzero value in 3xN input expands to a plus/cross pattern at its corresponding 3x3 tile position in a 3Nx3N output.  
  _trick:_ Four repeated Sub/Mul/Less/Cast+Reshape+Split blocks each handle one tile row; Mul masks each block's cross pattern; Sum overlays all blocks.  `[Mul,Less,Reshape,Split,Sum]`

## gravity  (2 tasks)
- **task073** (cost 300) — Gravity: each 1 above a 5 falls down to touch the 5; 5-row stays fixed.  
  _trick:_ Single Conv with a 300-element learned kernel directly maps every 5x5 input pattern to its output in one op; no conditionals needed.  `[Conv]`
- **task078** (cost 11496) — Move each vertical column of 2s upward until it touches the bottom edge of the 1-shape, filling gaps with 0.  
  _trick:_ ReduceSum measures height of 1-region and length of 2-column; Sub+Relu computes vertical offset; Mul+Concat repositions 2s to dock against the 1-shape.  `[ReduceSum,Sub,Relu,Mul,Pad]`

## symmetry  (2 tasks)
- **task314** (cost 500) — Propagate rare marker colors (non-0, non-1) to their matching row or column across the tiled grid, enforcing symmetry within each tile region.  
  _trick:_ Single Conv with a 500-element weight tensor encodes all tile-region symmetry relationships in one convolution pass over the full 8x8 grid.  `[Conv]`
- **task074** (cost ?) — Grid is symmetric; replace the one asymmetric segment (e.g. a line of 9s) with its mirror-reflected counterpart.  
  _trick:_ ArgMax+Mod detects the axis of asymmetry; Transpose+Slice+Pad extract and re-place mirror segments; Equal confirms symmetric cells to keep.  `[ArgMax,Mod,Transpose,Slice,Equal]`

## reflect  (2 tasks)
- **task172** (cost 30) — Double the grid height by appending the rows in reverse order below the original rows.  
  _trick:_ Single Gather on axis 0 with a 30-elem index LUT (e.g. [0,1,2,2,1,0]) reorders rows in one op; zero parameters beyond the index constant.  `[Gather]`
- **task311** (cost 30) — Mirror-reflect the 3xN input horizontally and concatenate, producing a 3x2N palindrome.  
  _trick:_ Single Gather indexes columns in reversed+original order from a precomputed 30-element index table, producing the reflected concatenation in one op.  `[Gather]`

## reshape_mixed  (2 tasks)
- **task339** (cost 884) — Output a 1-row grid repeating the nonzero color once per nonzero cell in the input.  
  _trick:_ ReduceSum counts nonzero cells; ArgMax finds the nonzero color; OneHot+Gather constructs a row of that length; Pad finalizes shape.  `[ReduceSum,ArgMax,OneHot,Gather,Pad]`
- **task239** (cost 32234) — Count occurrences of each color; output rows sorted by descending count, zero-padded, colors as column headers.  
  _trick:_ ReduceSum counts per color per row/col; Sub/Abs/Less computes sorted rank; Concat+Pad assembles the frequency-histogram output.  `[ReduceSum,ReduceMax,Less,Concat,Pad]`

## periodic_tile  (1 tasks)
- **task007** (cost 5058) — Extract the diagonal color sequence from the corner stripe and tile it periodically across the full grid.  
  _trick:_ Single large-weight Conv encodes the full periodic diagonal LUT in one pass; no explicit Tile or loop needed.  `[Slice,Conv,Pad]`

## pattern_complete  (1 tasks)
- **task017** (cost 33807) — Detect which periodic color tile (period 5-7) fits the input; output the best-matching repeating tile.  
  _trick:_ Five parallel ReduceMax/Equal/And/ReduceSum chains score each candidate tile period; Where selects winner and Pad outputs it.  `[ReduceMax,Equal,And,ReduceSum,Where]`

## stamp_pattern  (1 tasks)
- **task075** (cost 9936) — Stamp the 3x3 pattern (left of separator column of 5s) at each nonzero cell in the right region.  
  _trick:_ Tile+Resize replicates the template; Slice extracts marker positions; Mul masks stamps at each marker location; Concat+Pad assembles output.  `[Tile,Resize,Slice,Mul,Pad]`

## rotate  (1 tasks)
- **task087** (cost 368) — Rotate the 3x3 grid 180 degrees (flip both axes).  
  _trick:_ Single Slice with step=-1 on both axes reverses rows and cols; Pad restores shape. Minimal 2-node graph.  `[Slice,Pad]`

## passthrough  (1 tasks)
- **task175** (cost 95663) — Pass the grid through unchanged; output equals input (identity for already-valid grids).  
  _trick:_ ArgMax detects the dominant stripe pattern; Where+Equal confirm no correction needed and forward the original values; Div normalizes but net result is identity.  `[ArgMax,Where,Equal,ReduceMax,Cast]`

## copy_and_place  (1 tasks)
- **task206** (cost 50085) — A small multi-color shape cluster and a single isolated marker pixel; copy and align the cluster so its anchor point coincides with the marker.  
  _trick:_ ArgMax finds marker; ReduceMin/ReduceMax compute shape bounding box; Sub+Add compute translation offset; Pad positions copy at new location; Or merges.  `[ArgMax,ReduceMin,ReduceMax,Sub,Pad]`

## symmetry_repair  (1 tasks)
- **task287** (cost ?) — Restore 4-fold rotational symmetry: replace a corrupted quadrant with the median of the other three symmetric counterparts.  
  _trick:_ Slice extracts quadrants; Max picks majority-of-three consistent value; Or/And composites corrected quadrant back; ArgMax identifies which quadrant is asymmetric.  `[Slice,ArgMax,Max,Or,Pad]`

## fill_pattern  (1 tasks)
- **task297** (cost 9171) — Fill zero rows below a header by cycling each column color from row 0, repeating the pattern with period = len(row 0).  
  _trick:_ Div+Floor computes row-phase; Equal selects column color for each blank row; Where fills zeros while preserving header rows.  `[Div,Floor,Equal,Where,ReduceSum]`

## sort  (1 tasks)
- **task301** (cost 35571) — Sort horizontal color runs by length ascending, gravity-align them to bottom-right, preserving longest run at bottom.  
  _trick:_ ReduceMax finds run lengths; Less+Cast ranks them; Sub+Abs computes right-aligned offset; Mul positions each run in output row.  `[ReduceMax,ReduceSum,Less,Sub,Mul]`

## inpaint  (1 tasks)
- **task305** (cost 3952) — Restore a corrupted diagonal color-cycle grid: each cell (r,c) should equal ((r+c) mod period) + 1, inferred from intact cells.  
  _trick:_ ReduceMax finds period; Mod computes expected value per cell; Equal mask needs only 4 ops total — no Where needed, Mod directly gives answer.  `[ReduceMax,Mod,Equal,Mul,Pad]`

## pattern_fill  (1 tasks)
- **task313** (cost 62782) — Extend the checkerboard pattern (two colors) to fill the full grid, erasing the solid-color border/margin region.  
  _trick:_ Slice extracts the checkerboard tile; Mul chains produce (i+j)%2 parity masks; Where selects between the two checkerboard colors across the full grid.  `[Slice,Mul,Add,Where,ReduceMax]`

## combine  (1 tasks)
- **task318** (cost 739) — Combine two halves of a 9-row grid split by a separator row: where both halves are nonzero output 3, else 0.  
  _trick:_ Slice extracts the upper and lower halves around the separator; Sub+Mul compute intersection; Sum+Concat with Pad produce the result; no learned constants.  `[Slice,Sub,Mul,Sum,Concat]`

## overlay  (1 tasks)
- **task321** (cost 5411) — Three panels of 4x4 are separated by column-2 dividers; overlay them by taking the nonzero value at each cell position across all three panels.  
  _trick:_ Six Conv ops (one per panel channel) extract and sum panel contributions; Slice separates the three regions; Sub+Mul zero-masks each panel before Sum.  `[Slice,Conv,Sub,Mul,Sum]`

## boolean_mask  (1 tasks)
- **task395** (cost 277) — Split input vertically; output 2 where NEITHER half has a mark, else 0.  
  _trick:_ Two Slices split top/bottom halves; Mul+Sub compute logical-NOR of the two binary masks; result scaled to 2 with no per-cell branch.  `[Slice,Mul,Sub,Concat]`
