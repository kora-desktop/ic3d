# Large models: performance design

How ic3d gets from "a model of a few million triangles" to "hundreds of millions, smoothly", the way Unreal's Nanite and virtual textures do, within what wgpu offers. Read before changing how meshes are stored, uploaded or drawn, or how textures are read.

## Where it stands

Measured with `examples/model_bench.rs` (headless Vulkan, 1920×1080 offscreen, 4× MSAA, shadow map, 120 frames orbiting; a Radeon 8060S integrated GPU, 2026-12). Times in milliseconds, memory in MiB.

| Model | Triangles | Load | CPU still | Peak memory | GPU geometry | Frame p50 / p95 |
|---|---|---|---|---|---|---|
| Sponza (glTF, 103 parts) | 0.26 M | 190 | 110 | 76 | 24 | 1.4 / 1.7 |
| Ship with 4K textures (glTF) | 0.17 M | 830 | 65 | 93 | 15 | 0.9 / 1.0 |
| Stanford Dragon (PLY) | 0.87 M | 670 | 140 | 733 | 79 | 2.1 / 3.2 |
| Rungholt (OBJ, 84 parts) | 6.7 M | 4,960 | 570 | 1,528 | 613 | 10.2 / 13.3 |
| Thai statue (PLY) | 10 M | 6,040 | 1,060 | 8,176 | 915 | failed |
| Lucy (PLY) | 28 M | 13,620 | 2,650 | 22,931 | 2,568 | failed |

What limits it:

- **A buffer per mesh.** A window's device has wgpu's default limits, so one buffer holds at most 256 MiB: about 2.8 M unshared triangles. Bigger meshes failed to upload. Meshes are now split into chunks under the limit (below).
- **Unshared vertices.** Loaders hand out three 32-byte vertices per triangle, about 96 bytes a triangle, where an indexed mesh needs about 28. `Mesh::indexed` exists; the loaders move to it next.
- **The PLY reader.** It builds a map per vertex and per face: Lucy's 530 MB file peaks at 23 GB. A streaming reader of binary PLY needs about the size of the result.
- **Every triangle, every frame, twice.** The shadow pass and the main pass draw the whole mesh at full detail, though 1920×1080 has 2 M pixels: Lucy draws 28 M triangles for at most 2 M visible ones.
- **Textures are averaged, not drawn.** Every image is decoded at load to find its mean colour (most of the 4K ship's 830 ms), then thrown away.

## Phases

### 1. GPU-resident, chunked, indexed (now)

- `Mesh` holds vertices and, optionally, `u32` indices. `Mesh::upload` cuts it into chunks of at most `MeshBuffer::CHUNK_TRIANGLES` (262,144) triangles whose buffers fit the device limit, each with its own box. Nothing about the mesh is touched per frame: the widget re-uploads only when a fingerprint changes.
- Draws are indexed where the mesh is. `RenderPipeline3D::draw_visible` skips chunks whose box is outside the view; the shadow pass still draws every chunk, since something off screen can shade what is on it. Chunks in file order are not compact in space, so culling saves little until phase 3 makes them clusters.
- Loaders build indexed meshes and binary PLY is read by a streaming parser. Wireframes that need barycentric UVs unshare the mesh only when the wireframe is turned on.

### 2. Real materials (next)

The vertex format and the bind groups change once, here, before LOD depends on them:

- Vertex colour as an attribute; base-colour, normal, metallic-roughness, emissive and occlusion textures with their samplers in a material bind group (group 2), and alpha mask, blend and double-sided as pipeline variants.
- Textures upload with full mip chains. The material table is a storage buffer indexed per instance, so a part changes material without a new bind group.
- The CPU rasteriser stays the reference for flat colour and keeps drawing thumbnails and stills.

### 3. Clusters and continuous LOD (the Nanite approach)

- At load, off the main thread: split each mesh into clusters of about 128 triangles (`meshopt::build_meshlets`), group neighbours, simplify each group to half its triangles with its outer edges locked (`meshopt::simplify`), split the result into clusters again, and repeat to a single root. The result is a DAG in which every cluster knows its own error and its parent's error.
- Per frame, a compute pass walks the clusters: draw one whose own projected error is under a pixel and whose parent's is over. Cull by box and by a normal cone, write the survivors to an indirect argument buffer, and draw with `multi_draw_indexed_indirect` where the adapter has it (Vulkan, Metal, DX12), or one indirect draw per cluster batch where it does not.
- Nanite's own rasteriser of tiny triangles in software and its visibility buffer need 64-bit atomics on images, which wgpu does not offer on every backend. ic3d keeps the hardware rasteriser; LOD keeps triangles at about a pixel, where it does well enough.
- Until the compute path lands, the first step is in: levels per chunk (below).

#### Levels per chunk (now, feature `lod`)

- `Mesh::lod()` builds a `LodMesh` on every core. It welds the mesh (a mesh with a normal per face, as scans without normals load, first gets its normals smoothed across edges under 45°), sorts its triangles in space (`meshopt::spatial_sort_triangles`) and cuts them into chunks of 65,536 triangles. Each chunk is halved again and again by `meshopt::simplify` with its border locked, so neighbouring chunks at different levels meet without cracks, until a halving no longer removes 15 % or 256 triangles remain.
- Each level uses a subset of the finer level's vertices. Vertices are stored coarsest first, so a level uses a prefix of the vertex list, and the index lists are stored coarsest first too: phase 4 can upload a chunk's coarse levels alone.
- `RenderPipeline3D::draw_lod` picks, per chunk, the coarsest level whose error covers at most a pixel (`LodView::max_error`) at the chunk's nearest point, for the instance nearest the camera. A vertex the next level drops carries a morph target, the nearest vertex that level keeps along the mesh's edges; as the chunk shrinks on screen the vertices slide onto their targets, and the switch happens when they arrive, so nothing pops. The weight comes from the distance alone: no state between frames.
- The scene widget draws a mesh of 131,072 triangles or more in full at once and builds its levels on a worker thread, swapping them in when ready. Shadows use the same levels, without culling.

Measured like the table above, 1920×1080, 120 frames orbiting at the framed view. Build is on 32 threads.

| Model | Triangles | Level build | Drawn (p50) | Frame p50 / p95 before | Frame p50 / p95 with levels |
|---|---|---|---|---|---|
| Thai statue | 10 M | 4.2 s | 0.60 M | 15.8 / 19.1 | 2.0 / 3.2 |
| Lucy | 28 M | 12.1 s | 1.07 M | 38.0 / 39.7 | 3.2 / 4.3 |
| Rungholt | 6.7 M | 1.9 s | 6.67 M | 13.8 / 16.5 | 12.0 / 13.9 |
| Generated terrain (`gen:100`, 64 tiles) | 100 M | 29.5 s | 3.1 M | 137 / 141 | 15.1 / 20.6 |

- Rungholt is blocks: every face meets its neighbours at a right angle or a texture seam, so there is little to simplify.
- The coarsest a chunk gets is bounded by its locked border, about 1,500 triangles: the terrain's 1,536 chunks never draw fewer than 2.4 M. Merging neighbouring chunks' coarse levels, the cluster DAG above, lifts that bound.

### 4. Mesh streaming

- Store the cluster DAG in a cache file next to the model's thumbnail cache, coarse levels first, laid out to be memory-mapped. A second open skips the clusterisation and the parsing.
- Show the root levels at once, then load finer clusters in the order the view asks for them, under a GPU memory budget the app sets, dropping the least recently drawn when over it. Loading runs on worker threads; uploads go through `queue.write_buffer` into a few large pooled buffers, not a buffer per cluster.

#### Streaming chunk levels (now, feature `lod`)

- The scene widget draws a large mesh (131,072 triangles or more) at once as a preview: about 131,072 triangles clustered by `meshopt::simplify_sloppy` from an even spread of the mesh's triangles, so it takes the same time for any size.
- A worker builds the levels meanwhile. They go to the GPU coarsest only: each chunk holds a prefix of its vertices and indices, from its finest resident level down.
- Each frame, `stream` asks each chunk for the level twice its size on screen needs, and uploads finer levels, largest on screen first, under a `StreamBudget`: 768 MiB resident and 48 MiB a frame by default, a choice for an integrated laptop GPU that shares memory with the desktop. When the budget is full, detail beyond what the view needs goes from the chunks smallest on screen first. A chunk without the level it wants draws its finest resident one.

`model_bench --stream 768`, after loading, on the same GPU at 1920×1080. "Shown" is the preview's build, upload and first frame, without the bench's wireframe copy (`barycentric_ms`). "Resident" is the most the GPU held, against every level uploaded at once:

| Model | Shown | Levels built | Resident | All levels | Frame p50 / p95 |
|---|---|---|---|---|---|
| Lucy | 0.9 s | 17 s | 62 MiB | 2,139 MiB | 4.8 / 7.4 |
| Generated terrain (`gen:100`) | 0.3 s | 28 s | 193 MiB | 8,048 MiB | 15.1 / 21.1 |

Each refined to what its view needs within two frames of the levels arriving. The levels' build is what stands between the preview and full detail; the cache file above removes it on a second open.

### 5. Texture streaming

- Read KTX2 with Basis Universal supercompression (`KHR_texture_basisu`) and transcode to what the adapter samples: BC7 on desktop, ASTC on phones and Apple, RGBA8 otherwise. That is 4 to 8 times less memory than RGBA8 and no decode on the main thread.
- Upload the mip tail (64×64 and down) first, then finer mips as the screen needs them, picked from each material's on-screen size, under a residency budget. Textures that are not KTX2 (PNG, JPEG) are decoded off the main thread and mipmapped on the GPU; a cache can keep a transcoded copy.

#### Mips streamed coarse to fine (now, `StreamedTexture`)

- A `StreamedTexture` uploads its mips of 64 texels and fewer across at once. Each frame the caller notes how many pixels across it covers (`request`), and `stream_textures` refines one mip per texture and frame, largest on screen first, under a `TextureBudget`: 256 MiB resident and 16 MiB a frame by default. Textures no one requested drop back to the tail. A texture whose view changed is bound again.
- Not yet wired into the materials, which a change to `GpuMaterial`'s texture slots does next.

## What is realistic

| Now | Later |
|---|---|
| Chunked, indexed uploads; culling; streaming PLY; whole-mesh LOD levels; textures and real materials | The cluster DAG with GPU selection; the disk cache and streaming; KTX2 and basisu; a texture residency budget |

A viewer of single files gets most of the gain from phases 1 and 2 and the whole-mesh LOD levels. Scenes with many models, such as 3D scenes in generated pages or a desktop in 3D, need phases 3 to 5: many objects of which few are close, where per-cluster LOD and streaming under a budget matter more than any one mesh.
