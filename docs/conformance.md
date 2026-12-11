# Model conformance

`go-task conformance` reads every public sample model in `conformance/manifest.json` and reports whether it loads and draws. The set is the Khronos glTF sample assets, at a pinned commit, plus some OBJ, STL and PLY files: Stanford scans, McGuire's Cornell boxes, Keenan Crane's Spot, 3DBenchy and others. The files are downloaded once into `~/.cache/ic3d-conformance`, or `$IC3D_CONFORMANCE_CACHE`, and each is checked against its SHA-256. No sample is committed. The nightly `Model conformance` workflow runs the same check and uploads the report.

Each model is drawn with the CPU rasteriser (`model::raster::thumbnail`), the fitted still a viewer shows, at rest. Colours are tone mapped with Khronos PBR Neutral. Each draw runs in its own process with a time and memory limit, so a crash or hang shows up as a result. The report in `report/` has:

- `matrix.md`: one row per model. Its class is renders, renders with differences (the file uses something that is not drawn, listed by `Model::unsupported`), fails to load (with the error a viewer shows), crash or hang. It also gives a similarity score against the Khronos screenshot: the overlap of the two pictures' colour histograms, from 0 to 1. The score ignores framing, so it is only a rough guide.
- `sheet-NN.png`: numbered contact sheets, our picture beside the reference. Look at them before trusting a class.

To change the set, edit `conformance/sources.json`. Then run `python3 scripts/conformance.py manifest`. When the GitHub API is rate limited, add `--tree <file>` with the git tree saved by `gh api`.

## What is read and drawn

| Feature | glTF / GLB | OBJ | STL | PLY |
|---|---|---|---|---|
| Triangles, strips, fans, quads, n-gons | yes | yes (negative indices too) | yes | yes |
| Points | small solids | not read | - | small solids (point clouds) |
| Lines, line strips and loops | thin tubes, with vertex colours | not read | - | - |
| Node tree, multiple meshes | the default scene; `Model::scenes` lists them all and `Model::load_scene` reads another | groups and objects | - | - |
| Base colour, metallic, roughness | yes | MTL `Kd`, `d`, `Ns` | - | - |
| Base colour texture, samplers, wrap modes | yes | `map_Kd` | - | - |
| Embedded, external and data-URI buffers and images | yes | external | - | - |
| PNG, JPEG, WebP (`EXT_texture_webp`) | yes | yes | - | - |
| Multiple UV sets, `KHR_texture_transform` | yes | - | - | - |
| Vertex colours | `COLOR_0` | `v x y z r g b` | VisCAM and Magics facet colours | `red green blue (alpha)` |
| Normal maps | yes | no | - | - |
| Emissive, `KHR_materials_emissive_strength` | yes | no | - | - |
| Alpha mask and blend, double sided | yes | `d` | - | - |
| `KHR_materials_unlit` | yes | - | - | - |
| Skins and morph targets | yes, at rest and in node animations | - | - | - |
| Node animations (step, linear, cubic) | yes | - | - | - |
| Morph weight animations | yes | - | - | - |
| `KHR_animation_pointer` | node transforms, weights and visibility; material colour, metallic, roughness, emissive, alpha cutoff and texture transforms; light colour, intensity, range and cones (other paths listed) | - | - | - |
| Quantized and sparse accessors, `KHR_mesh_quantization` | yes | - | - | - |
| `EXT_mesh_gpu_instancing`, `KHR_node_visibility` | yes | - | - | - |
| Metallic-roughness and occlusion textures | yes | - | - | - |
| IOR, specular, transmission, volume, clearcoat, sheen, iridescence, anisotropy, dispersion | yes, approximated (below) | - | - | - |
| Spec-gloss (`KHR_materials_pbrSpecularGlossiness`) | converted to metal-rough; textured values by their averages | - | - | - |
| `KHR_materials_scatter` | approximated (below) | - | - | - |
| `KHR_lights_punctual` | directional, point and spot lights add to the viewer's light | - | - | - |
| The file's cameras | `Model::cameras`, `raster::render_camera`; the thumbnail frames the model itself | - | - | - |
| Draco (`KHR_draco_mesh_compression`) | yes, with `draco-core` (Rust) | - | - | - |
| meshopt (`EXT_` and `KHR_meshopt_compression`, all filters) | yes, with `meshopt` (the reference C++ decoder, built by `cc`) | - | - | - |
| KTX2 / Basis Universal (`KHR_texture_basisu`, ETC1S and UASTC) | yes, with `basis_transcoder` (the reference C++ transcoder, built by `cc`) | - | - | - |
| Any other required extension | refused with "it uses …, which this viewer can't show yet" | - | - | - |

## How the CPU rasteriser shades

`model::shading` follows the glTF sample viewer's BRDF: GGX with Smith visibility, Lambert diffuse and Schlick Fresnel, lit by a neutral studio environment (a bright sky over a darker floor and one soft key light), a light near the eye and the file's lights, then tone mapped with Khronos PBR Neutral. A still does not need the full cost, so some parts are cheap stand-ins:

- The environment is analytic. Its blur by roughness and the split-sum term (Karis's fit) are approximations of a prefiltered map.
- Transmission shows what is behind the surface without bending it, tinted by the base colour and the volume's attenuation; rough glass adds some of the room's light. Dispersion does not split colours.
- Sheen and iridescence use fitted curves; anisotropy bends the reflection along its direction.
- Scattering takes the light that transmission would pass and sends it back out in the multiscatter colour: diffuse light wrapped past the side a light falls on, and a glow where a light is behind the surface. It does not blur light under the surface.

## GPU against CPU

`python3 scripts/conformance.py gpu target/release/examples/model_conformance` draws every sample's still with the CPU rasteriser and with `GpuRaster` on the GPU (headless Vulkan, one model at a time), and ranks them by mean difference per channel in `gpu.md`, with sheets of GPU (left) and CPU pictures. CI has no GPU for 236 models; `tests/gpu_model_tests.rs` checks the fixture models on lavapipe. Remaining differences: edges and texture filtering (the GPU uses mipmaps), vertex colours (decoded with a 2.2 power), and a second UV set (`MultiUVTest`).

