// ic3d: Surface material, group 2 (matches MaterialUniforms).
struct MaterialUniforms {
    base_color: vec4<f32>,
    // x: alpha cut-off (-1 keeps every pixel), y: normal scale,
    // z: occlusion strength, w: unlit.
    params: vec4<f32>,
    // x: metallic, y: roughness, z: transmission, w: index of refraction.
    finish: vec4<f32>,
    // rgb: emitted light, a: blends.
    emissive: vec4<f32>,
    // x: clearcoat, y: clearcoat roughness, z: sheen roughness, w: specular.
    coat: vec4<f32>,
    // rgb: sheen colour, a: iridescence.
    sheen: vec4<f32>,
    // rgb: specular colour, a: volume thickness.
    specular_color: vec4<f32>,
    // rgb: attenuation colour, a: attenuation distance (0: none).
    attenuation: vec4<f32>,
    // x: film ior, y: film thickness (nm), z: anisotropy, w: its rotation.
    film: vec4<f32>,
    // rgb: scatter colour, a: share of light scattered.
    scatter: vec4<f32>,
    // Each slot's UV transform as two rows; the first row's w is 1 when the
    // slot has a texture.
    uv: array<vec4<f32>, 16>,
}

@group(2) @binding(0) var<uniform> material: MaterialUniforms;
@group(2) @binding(1) var material_base_color_texture: texture_2d<f32>;
@group(2) @binding(2) var material_sampler: sampler;
@group(2) @binding(3) var material_metallic_roughness_texture: texture_2d<f32>;
@group(2) @binding(4) var material_metallic_roughness_sampler: sampler;
@group(2) @binding(5) var material_normal_texture: texture_2d<f32>;
@group(2) @binding(6) var material_normal_sampler: sampler;
@group(2) @binding(7) var material_occlusion_texture: texture_2d<f32>;
@group(2) @binding(8) var material_occlusion_sampler: sampler;
@group(2) @binding(9) var material_emissive_texture: texture_2d<f32>;
@group(2) @binding(10) var material_emissive_sampler: sampler;
@group(2) @binding(11) var material_transmission_texture: texture_2d<f32>;
@group(2) @binding(12) var material_transmission_sampler: sampler;
@group(2) @binding(13) var material_clearcoat_texture: texture_2d<f32>;
@group(2) @binding(14) var material_clearcoat_sampler: sampler;
@group(2) @binding(15) var material_sheen_texture: texture_2d<f32>;
@group(2) @binding(16) var material_sheen_sampler: sampler;

// The UV texture `slot` (MaterialSlot order) is read at.
fn material_uv(slot: u32, uv: vec2<f32>) -> vec2<f32> {
    let p = vec3(uv, 1.0);
    return vec2(dot(material.uv[slot * 2u].xyz, p), dot(material.uv[slot * 2u + 1u].xyz, p));
}

// The surface colour at a fragment: the material's base colour times its
// texture at the UV times the vertex colour (linear RGBA). Fragments under
// the material's alpha cut-off are dropped.
fn material_base_color(in: VertexOut) -> vec4<f32> {
    let texel = textureSample(material_base_color_texture, material_sampler, material_uv(0u, in.uv));
    let color = material.base_color * texel * in.color;
    if color.a < material.params.x {
        discard;
    }
    return color;
}

// Physically based shading of the material, as the glTF sample viewer does
// it, lit by a neutral studio environment and the scene's lights, tone
// mapped. Returns premultiplied colour and coverage: a blended material
// draws with premultiplied blending, an opaque one has coverage 1.
//
//   @fragment
//   fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
//       return material_shade(in);
//   }
//
// Transmission shows what is behind unbent, tinted by the surface and its
// volume as far as one coverage value can.
fn material_shade(in: VertexOut) -> vec4<f32> {
    let s = material_surface(in);
    if material.params.w > 0.5 {
        let unlit = material_tone_map(s.base + s.glow);
        return vec4(unlit * s.alpha, s.alpha);
    }
    var lit = material_environment_light(s, scene.ambient);
    for (var i = 0u; i < scene.light_count; i++) {
        let incoming = material_incoming(lights[i], in.world_pos);
        let radiance = vec3(incoming.w) * lights[i].color;
        lit += material_light(s, incoming.xyz, radiance) + material_subsurface(s, incoming.xyz, radiance);
    }
    let color = material_tone_map(lit + s.glow);
    let through = material_through(s);
    if material.emissive.a < 0.5 {
        return vec4(color, 1.0);
    }
    // What is behind keeps `1 - coverage` of itself.
    let keep = vec3(1.0) - (vec3(1.0) - clamp(through, vec3(0.0), vec3(1.0))) * s.alpha;
    let coverage = 1.0 - (keep.r + keep.g + keep.b) / 3.0;
    return vec4(color * s.alpha, coverage);
}

// The share of what is behind a blended fragment that still shows through
// it, per channel. A pipeline whose shader has an `fs_through` entry
// returning it multiplies the target by it before `material_shade` adds the
// surface's own light, so glass tints what is behind it.
fn material_keep(in: VertexOut) -> vec3<f32> {
    let s = material_surface(in);
    var through = vec3(0.0);
    if material.params.w < 0.5 {
        through = material_through(s);
    }
    return vec3(1.0) - (vec3(1.0) - clamp(through, vec3(0.0), vec3(1.0))) * s.alpha;
}

// Direction towards light `light` from `point` (xyz) and the share of its
// intensity that arrives (w), as `KHR_lights_punctual` falls off.
fn material_incoming(light: GpuLight, point: vec3<f32>) -> vec4<f32> {
    if light.light_type == LIGHT_DIRECTIONAL {
        return vec4(-light.direction, light.intensity);
    }
    let d = light.position - point;
    let distance = max(length(d), 1e-4);
    let towards = d / distance;
    var f = light.intensity / (distance * distance);
    if light.range > 0.0 {
        f *= clamp(1.0 - pow(distance / light.range, 4.0), 0.0, 1.0);
    }
    if light.light_type == LIGHT_SPOT {
        let span = max(light.inner_cone_cos - light.outer_cone_cos, 1e-4);
        let t = clamp((dot(-towards, light.direction) - light.outer_cone_cos) / span, 0.0, 1.0);
        f *= t * t;
    }
    return vec4(towards, f);
}


struct MaterialSurface {
    base: vec3<f32>,
    alpha: f32,
    glow: vec3<f32>,
    metallic: f32,
    roughness: f32,
    occlusion: f32,
    normal: vec3<f32>,
    view: vec3<f32>,
    n_v: f32,
    // Unit tangent along U; zero without UVs.
    tangent: vec3<f32>,
    f0: vec3<f32>,
    f90: vec3<f32>,
    transmission: f32,
    clearcoat: f32,
    sheen: vec3<f32>,
}

const MATERIAL_PI: f32 = 3.14159265;

// Every texture read, and the derivatives the normal map needs, before any
// branch: sampling needs uniform control flow.
fn material_surface(in: VertexOut) -> MaterialSurface {
    let uv_base = material_uv(0u, in.uv);
    let uv_normal = material_uv(2u, in.uv);
    let base_texel = textureSample(material_base_color_texture, material_sampler, uv_base);
    let mr = textureSample(material_metallic_roughness_texture, material_metallic_roughness_sampler, material_uv(1u, in.uv));
    let bump = textureSample(material_normal_texture, material_normal_sampler, uv_normal);
    let ao = textureSample(material_occlusion_texture, material_occlusion_sampler, material_uv(3u, in.uv));
    let glow = textureSample(material_emissive_texture, material_emissive_sampler, material_uv(4u, in.uv));
    let tr = textureSample(material_transmission_texture, material_transmission_sampler, material_uv(5u, in.uv));
    let cc = textureSample(material_clearcoat_texture, material_clearcoat_sampler, material_uv(6u, in.uv));
    let sh = textureSample(material_sheen_texture, material_sheen_sampler, material_uv(7u, in.uv));
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(uv_normal);
    let duv2 = dpdy(uv_normal);

    var color = material.base_color * base_texel * in.color;
    if color.a < material.params.x {
        discard;
    }
    if material.emissive.a < 0.5 {
        color.a = 1.0;
    }

    var s: MaterialSurface;
    s.base = color.rgb;
    s.alpha = color.a;
    s.glow = material.emissive.rgb * glow.rgb;
    s.view = normalize(scene.camera_position - in.world_pos);
    let face = normalize(cross(dp1, dp2));
    var n = in.world_normal;
    if dot(n, n) < 1e-12 {
        n = face;
    }
    n = normalize(n);

    // The tangent frame from how UVs change across the screen.
    let det = duv1.x * duv2.y - duv2.x * duv1.y;
    var t = vec3(0.0);
    var b = vec3(0.0);
    if abs(det) > 1e-12 {
        t = (dp1 * duv2.y - dp2 * duv1.y) / det;
        b = (dp2 * duv1.x - dp1 * duv2.x) / det;
        t = normalize(t - n * dot(n, t));
        b = b - n * dot(n, b) - t * dot(t, b);
        if dot(b, b) > 1e-12 {
            b = normalize(b);
        }
    }
    if material.uv[4].w > 0.5 && dot(t, t) > 0.5 {
        let k = material.params.y;
        let m = vec3((bump.x * 2.0 - 1.0) * k, (bump.y * 2.0 - 1.0) * k, bump.z * 2.0 - 1.0);
        let bent = t * m.x + b * m.y + n * m.z;
        if dot(bent, bent) > 1e-12 {
            n = normalize(bent);
        }
    }
    // Both sides are lit alike: turn the normal towards the eye.
    if dot(n, s.view) < 0.0 {
        n = -n;
    }
    s.normal = n;
    s.tangent = t;
    s.n_v = clamp(dot(n, s.view), 1e-4, 1.0);
    s.metallic = clamp(material.finish.x * mr.b, 0.0, 1.0);
    s.roughness = clamp(material.finish.y * mr.g, 0.03, 1.0);
    s.occlusion = 1.0 + material.params.z * (ao.r - 1.0);
    s.transmission = clamp(material.finish.z * tr.r, 0.0, 1.0) * (1.0 - s.metallic);
    s.clearcoat = clamp(material.coat.x * cc.r, 0.0, 1.0);
    s.sheen = material.sheen.rgb * sh.rgb;

    // Dielectric reflection from the IOR and the specular extension.
    let ior = material.finish.w;
    let specular = material.coat.w;
    let f0_ior = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let f0_dielectric = min(material.specular_color.rgb * f0_ior, vec3(1.0)) * specular;
    s.f0 = mix(f0_dielectric, s.base, s.metallic);
    s.f90 = mix(vec3(specular), vec3(1.0), s.metallic);
    let iridescence = material.sheen.a;
    if iridescence > 0.0 {
        s.f0 = mix(s.f0, material_thin_film(s.n_v, s.f0), iridescence);
    }
    return s;
}

// The neutral studio: a bright sky over a darker floor with one soft key
// light, blurred by `roughness`.
fn material_environment(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let r = clamp(roughness, 0.0, 1.0);
    let w = 0.15 + 0.85 * r;
    let t = smoothstep(-w, w, dir.y);
    let sky = mix(vec3(0.62, 0.64, 0.68), vec3(0.85), t * t);
    let key_dir = normalize(vec3(-0.45, 0.75, 0.5));
    let p = 2.0 + 120.0 * pow(1.0 - r, 3.0);
    let key = pow(max(dot(dir, key_dir), 0.0), p) * (p + 2.0) / (MATERIAL_PI * 12.0);
    return mix(vec3(0.22), sky, t) + vec3(key);
}

// Light from the environment, scaled by `ambient`.
fn material_environment_light(s: MaterialSurface, ambient: f32) -> vec3<f32> {
    let n = s.normal;
    let v = s.view;
    // Anisotropy bends the reflection along the stretched direction.
    var reflect_n = n;
    var reflect_rough = s.roughness;
    let strength = material.film.z;
    if abs(strength) > 1e-3 && dot(s.tangent, s.tangent) > 0.5 {
        let b0 = cross(n, s.tangent);
        let rot = material.film.w;
        let t = normalize(s.tangent * cos(rot) + b0 * sin(rot));
        let b = cross(n, t);
        var along = t;
        if strength >= 0.0 {
            along = b;
        }
        let stretched = material_normalize_or(cross(cross(along, v), along), n);
        let bend = abs(strength) * max(1.0 - s.roughness, 0.2);
        reflect_n = material_normalize_or(mix(n, stretched, bend), n);
        reflect_rough = min(s.roughness + abs(strength) * 0.3, 1.0);
    }
    let reflected = material_normalize_or(2.0 * dot(v, reflect_n) * reflect_n - v, n);
    let ab = material_env_brdf(s.n_v, reflect_rough);
    let fresnel = material_schlick(s.f0, s.f90, s.n_v);
    let irradiance = material_environment(n, 1.0) * ambient;
    let diffuse = s.base * (1.0 - s.metallic);
    var color = material_environment(reflected, reflect_rough) * ambient * (s.f0 * ab.x + s.f90 * ab.y) * s.occlusion;
    let scatter = material_scatter(s);
    color += diffuse * irradiance * (vec3(1.0) - fresnel) * (1.0 - s.transmission) * (1.0 - scatter) * s.occlusion;
    color += material.scatter.rgb * scatter * irradiance * (vec3(1.0) - fresnel) * s.occlusion;
    // Rough glass frosts: some of the room's light spreads through it.
    color += material_volume_tint(s) * irradiance * s.transmission * s.roughness * 0.5;

    if max(s.sheen.r, max(s.sheen.g, s.sheen.b)) > 0.0 {
        color = color * material_sheen_scale(s) + s.sheen * irradiance * material_sheen_albedo(s) * s.occlusion;
    }
    if s.clearcoat > 0.0 {
        let cr = clamp(material.coat.y, 0.03, 1.0);
        let fc = material_schlick(vec3(0.04), vec3(1.0), s.n_v).x * s.clearcoat;
        let coat_ab = material_env_brdf(s.n_v, cr);
        let coat_reflected = material_normalize_or(2.0 * s.n_v * n - v, n);
        color = color * (1.0 - fc)
            + material_environment(coat_reflected, cr) * ambient * (0.04 * coat_ab.x + coat_ab.y) * s.clearcoat;
    }
    return color;
}

// Light reflected towards the eye from `radiance` arriving along `dir` (unit,
// towards the light).
fn material_light(s: MaterialSurface, dir: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
    let n_l = dot(s.normal, dir);
    if n_l <= 0.0 {
        return vec3(0.0);
    }
    let h = material_normalize_or(dir + s.view, s.normal);
    let n_h = dot(s.normal, h);
    let f = material_schlick(s.f0, s.f90, max(dot(s.view, h), 0.0));
    let spec = f * material_ggx(n_h, s.n_v, n_l, s.roughness);
    let diffuse = (vec3(1.0) - f) * s.base * (1.0 - s.metallic) / MATERIAL_PI * (1.0 - s.transmission)
        * (1.0 - material_scatter(s));
    var color = (diffuse + spec) * radiance * n_l;

    if max(s.sheen.r, max(s.sheen.g, s.sheen.b)) > 0.0 {
        color = color * material_sheen_scale(s)
            + s.sheen * radiance * n_l * material_sheen_albedo(s) / MATERIAL_PI;
    }
    if s.clearcoat > 0.0 {
        let cr = clamp(material.coat.y, 0.03, 1.0);
        let fc = material_schlick(vec3(0.04), vec3(1.0), s.n_v).x * s.clearcoat;
        let fl = material_schlick(vec3(0.04), vec3(1.0), max(dot(s.view, h), 0.0)).x;
        color = color * (1.0 - fc) + vec3(fl * material_ggx(n_h, s.n_v, n_l, cr) * s.clearcoat * n_l) * radiance;
    }
    return color;
}

// The share of light that scatters under the surface.
fn material_scatter(s: MaterialSurface) -> f32 {
    return clamp(material.scatter.a, 0.0, 1.0) * (1.0 - s.metallic);
}

// Scattered light from one light: wrapped past the terminator, and glowing
// through where the light is behind (as `subsurface` in the CPU shading).
fn material_subsurface(s: MaterialSurface, dir: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
    let scatter = material_scatter(s);
    if scatter <= 0.0 {
        return vec3(0.0);
    }
    let wrapped = max((dot(s.normal, dir) + 0.5) / 1.5, 0.0);
    let behind = pow(max(dot(s.view, -dir), 0.0), 4.0) * 0.5;
    return material.scatter.rgb * scatter * radiance * (wrapped / MATERIAL_PI + behind);
}

// The share of what is behind that shows through, per channel.
fn material_through(s: MaterialSurface) -> vec3<f32> {
    if s.transmission <= 0.0 {
        return vec3(0.0);
    }
    let fresnel = material_schlick(s.f0, s.f90, s.n_v);
    var through = material_volume_tint(s) * (vec3(1.0) - fresnel) * s.transmission;
    if max(s.sheen.r, max(s.sheen.g, s.sheen.b)) > 0.0 {
        through *= material_sheen_scale(s);
    }
    if s.clearcoat > 0.0 {
        through *= 1.0 - material_schlick(vec3(0.04), vec3(1.0), s.n_v).x * s.clearcoat;
    }
    return through;
}

// The surface colour, darkened by the volume behind it.
fn material_volume_tint(s: MaterialSurface) -> vec3<f32> {
    let thickness = material.specular_color.a;
    let distance = material.attenuation.a;
    if thickness <= 0.0 || distance <= 0.0 {
        return s.base;
    }
    return s.base * pow(max(material.attenuation.rgb, vec3(1e-4)), vec3(thickness / distance));
}

// The fragment's alpha, before transmission.
fn material_alpha(s: MaterialSurface) -> f32 {
    return s.alpha;
}

// Khronos PBR Neutral tone mapping: colours under about 0.76 stay as they
// are, brighter ones roll off towards white instead of clipping.
fn material_tone_map(color: vec3<f32>) -> vec3<f32> {
    let start = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color.r, min(color.g, color.b));
    var offset = 0.04;
    if x < 0.08 {
        offset = x - 6.25 * x * x;
    }
    let c = color - vec3(offset);
    let peak = max(c.r, max(c.g, c.b));
    if peak < start {
        return c;
    }
    let d = 1.0 - start;
    let new_peak = 1.0 - d * d / (peak + d - start);
    let scaled = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(scaled, vec3(new_peak), g);
}

fn material_sheen_albedo(s: MaterialSurface) -> f32 {
    let sr = clamp(material.coat.z, 0.07, 1.0);
    let grazing = pow(1.0 - s.n_v, 1.0 + 4.0 * (1.0 - sr));
    return 0.1 + 0.6 * grazing + 0.2 * sr;
}

fn material_sheen_scale(s: MaterialSurface) -> f32 {
    let sr = clamp(material.coat.z, 0.07, 1.0);
    return 1.0 - max(s.sheen.r, max(s.sheen.g, s.sheen.b)) * (0.25 + 0.3 * sr);
}

// GGX distribution times Smith height-correlated visibility.
fn material_ggx(n_h: f32, n_v: f32, n_l: f32, roughness: f32) -> f32 {
    let a2 = pow(roughness * roughness, 2.0);
    let d = n_h * n_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / max(MATERIAL_PI * d * d, 1e-8);
    let gv = n_l * sqrt(n_v * n_v * (1.0 - a2) + a2);
    let gl = n_v * sqrt(n_l * n_l * (1.0 - a2) + a2);
    return distribution * 0.5 / max(gv + gl, 1e-6);
}

fn material_schlick(f0: vec3<f32>, f90: vec3<f32>, cos_theta: f32) -> vec3<f32> {
    return f0 + (f90 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Karis's fit of the split-sum scale and bias for the environment.
fn material_env_brdf(n_v: f32, roughness: f32) -> vec2<f32> {
    let r = roughness * vec2(-1.0, -0.0275) + vec2(1.0, 0.0425);
    let c = roughness * -0.572 + 1.04;
    let d = roughness * 0.022 - 0.04;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_v)) * r.x + r.y;
    return vec2(-1.04 * a004 + c, 1.04 * a004 + d);
}

// A thin film's colour: light off its top and bottom adds or cancels by
// wavelength (red, green, blue).
fn material_thin_film(n_v: f32, f0: vec3<f32>) -> vec3<f32> {
    let eta = max(material.film.x, 1.0);
    let cos_t = sqrt(max(1.0 - (1.0 - n_v * n_v) / (eta * eta), 0.0));
    let path = 2.0 * eta * material.film.y * cos_t;
    let film = vec3(0.5) - 0.5 * cos(2.0 * MATERIAL_PI * path / vec3(650.0, 540.0, 450.0));
    let strength = max(max(f0.r, max(f0.g, f0.b)), 0.04);
    return min(film * (strength * 2.0 + 0.1), vec3(1.0));
}

fn material_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l = dot(v, v);
    if l < 1e-12 {
        return fallback;
    }
    return v * inverseSqrt(l);
}
