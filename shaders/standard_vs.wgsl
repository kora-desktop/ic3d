// ic3d: Standard vertex shader
@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let normal_mat = mat3x3<f32>(in.normal_mat_0, in.normal_mat_1, in.normal_mat_2);

    // A vertex the next coarser level drops slides onto its target as the
    // draw's level fades out, so the switch to that level does not pop.
    var position = in.position;
    if in.lod.x >= 0.0 && in.morph.w == in.lod.x {
        position = mix(position, in.morph.xyz, in.lod.y);
    }
    let world = model * vec4<f32>(position, 1.0);
    let wn = normalize(normal_mat * in.normal);

    var out: VertexOut;
    out.clip_pos = scene.view_projection * world;
    out.world_pos = world.xyz;
    out.world_normal = wn;
    out.uv = in.uv;
    out.material = in.material;
    out.color = vec4<f32>(pow(in.color.rgb, vec3<f32>(2.2)), in.color.a);
    // Shadow map lookup uses primary light (index 0)
    out.light_clip_pos = lights[0].shadow_projection * world;
    return out;
}
