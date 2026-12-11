// ic3d: The material shaded physically, as model stills are (needs MATERIAL_WGSL).
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return material_shade(in);
}

// For blended materials, drawn first: how much of what is behind each
// colour channel keeps, multiplied into the target.
@fragment
fn fs_through(in: VertexOut) -> @location(0) vec4<f32> {
    return vec4(material_keep(in), 1.0);
}
