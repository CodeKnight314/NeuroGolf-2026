# task354 — recolor blocks by column-header marker (EXAMINED, HARD — not built) @17007
FIXED 10x10. Several solid color-5 rectangles; row-0 has single marker cells (e.g. col2=2,col5=6,col9=8).
Output fills each rectangle with the marker color whose column falls within that rectangle's column span.
Associating header->rectangle and filling the whole (multi-column) block uniformly needs connected-
components (one marker per block, block spans many cols). CC-class, floors near cost. Skip.
