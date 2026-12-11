// ic3d: Surface material, group 2 (matches MaterialUniforms).
struct MaterialUniforms {
    base_color: vec4<f32>,
    // x: alpha cut-off (-1 keeps every pixel).
    params: vec4<f32>,
}

@group(2) @binding(0) var<uniform> material: MaterialUniforms;
@group(2) @binding(1) var material_base_color_texture: texture_2d<f32>;
@group(2) @binding(2) var material_sampler: sampler;

// The surface colour at a fragment: the material's base colour times its
// texture at the UV times the vertex colour (linear RGBA). Fragments under
// the material's alpha cut-off are dropped.
fn material_base_color(in: VertexOut) -> vec4<f32> {
    let texel = textureSample(material_base_color_texture, material_sampler, in.uv);
    let color = material.base_color * texel * in.color;
    if color.a < material.params.x {
        discard;
    }
    return color;
}
