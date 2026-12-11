// ic3d: Surface material, group 2 (matches MaterialUniforms).
struct MaterialUniforms {
    base_color: vec4<f32>,
    // x: alpha cut-off (-1 keeps every pixel).
    params: vec4<f32>,
    // x: metallic, y: roughness, z: transmission, w: index of refraction.
    finish: vec4<f32>,
    // rgb: emitted light.
    emissive: vec4<f32>,
    // x: clearcoat, y: clearcoat roughness, z: sheen roughness, w: specular.
    coat: vec4<f32>,
    // rgb: sheen colour, a: iridescence.
    sheen: vec4<f32>,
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

// Physically based shading of the material, as the glTF sample viewer does
// it, lit by a neutral studio environment and the caller's lights:
//
//   let s = material_surface(in, normalize(in.world_normal), view_dir);
//   var color = material_environment_light(s, scene.ambient);
//   for (...) { color += material_light(s, light_dir, radiance); }
//   return vec4(color, material_alpha(s));
//
// Transmission is drawn as see-through alpha; it does not bend what is behind.
struct MaterialSurface {
    base: vec3<f32>,
    alpha: f32,
    normal: vec3<f32>,
    view: vec3<f32>,
    n_v: f32,
    roughness: f32,
    f0: vec3<f32>,
    f90: vec3<f32>,
    // Share of light the base diffuses rather than lets through.
    opaque: f32,
}

const MATERIAL_PI: f32 = 3.14159265;

fn material_surface(in: VertexOut, normal: vec3<f32>, view: vec3<f32>) -> MaterialSurface {
    let color = material_base_color(in);
    let metallic = material.finish.x;
    let ior = material.finish.w;
    let specular = material.coat.w;
    var s: MaterialSurface;
    s.base = color.rgb;
    s.normal = normal;
    s.view = view;
    s.n_v = clamp(dot(normal, view), 1e-4, 1.0);
    s.roughness = clamp(material.finish.y, 0.03, 1.0);
    let f0_ior = pow((ior - 1.0) / (ior + 1.0), 2.0);
    s.f0 = mix(vec3(min(f0_ior, 1.0) * specular), color.rgb, metallic);
    s.f90 = mix(vec3(specular), vec3(1.0), metallic);
    let iridescence = material.sheen.a;
    if iridescence > 0.0 {
        s.f0 = mix(s.f0, material_thin_film(s.n_v, s.f0), iridescence);
    }
    let transmission = material.finish.z * (1.0 - metallic);
    s.opaque = 1.0 - transmission;
    let fresnel = material_schlick(s.f0, s.f90, s.n_v);
    let see_through = transmission * (1.0 - max(fresnel.r, max(fresnel.g, fresnel.b)));
    s.alpha = color.a * (1.0 - see_through);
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

// Light from the environment, scaled by `ambient`, plus emission.
fn material_environment_light(s: MaterialSurface, ambient: f32) -> vec3<f32> {
    let reflected = reflect(-s.view, s.normal);
    let ab = material_env_brdf(s.n_v, s.roughness);
    let fresnel = material_schlick(s.f0, s.f90, s.n_v);
    let irradiance = material_environment(s.normal, 1.0) * ambient;
    let diffuse = s.base * (1.0 - material.finish.x);
    var color = material_environment(reflected, s.roughness) * ambient * (s.f0 * ab.x + s.f90 * ab.y);
    color += diffuse * irradiance * (vec3(1.0) - fresnel) * s.opaque;
    // Rough glass frosts: some of the room's light spreads through it.
    color += s.base * irradiance * (1.0 - s.opaque) * s.roughness * 0.5;

    let sheen = material.sheen.rgb;
    if max(sheen.r, max(sheen.g, sheen.b)) > 0.0 {
        color = color * material_sheen_scale() + sheen * irradiance * material_sheen_albedo(s);
    }
    let coat = material.coat.x;
    if coat > 0.0 {
        let cr = clamp(material.coat.y, 0.03, 1.0);
        let fc = material_schlick(vec3(0.04), vec3(1.0), s.n_v).x * coat;
        let coat_ab = material_env_brdf(s.n_v, cr);
        color = color * (1.0 - fc)
            + material_environment(reflected, cr) * ambient * (0.04 * coat_ab.x + coat_ab.y) * coat;
    }
    return color + material.emissive.rgb;
}

// Light reflected towards the eye from `radiance` arriving along `dir` (unit,
// towards the light).
fn material_light(s: MaterialSurface, dir: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
    let n_l = dot(s.normal, dir);
    if n_l <= 0.0 {
        return vec3(0.0);
    }
    let h = normalize(dir + s.view);
    let n_h = dot(s.normal, h);
    let f = material_schlick(s.f0, s.f90, max(dot(s.view, h), 0.0));
    let spec = f * material_ggx(n_h, s.n_v, n_l, s.roughness);
    let diffuse = (vec3(1.0) - f) * s.base * (1.0 - material.finish.x) / MATERIAL_PI * s.opaque;
    var color = (diffuse + spec) * radiance * n_l;

    let sheen = material.sheen.rgb;
    if max(sheen.r, max(sheen.g, sheen.b)) > 0.0 {
        color = color * material_sheen_scale()
            + sheen * radiance * n_l * material_sheen_albedo(s) / MATERIAL_PI;
    }
    let coat = material.coat.x;
    if coat > 0.0 {
        let cr = clamp(material.coat.y, 0.03, 1.0);
        let fc = material_schlick(vec3(0.04), vec3(1.0), s.n_v).x * coat;
        let fl = material_schlick(vec3(0.04), vec3(1.0), max(dot(s.view, h), 0.0)).x;
        color = color * (1.0 - fc) + vec3(fl * material_ggx(n_h, s.n_v, n_l, cr) * coat * n_l) * radiance;
    }
    return color;
}

// The fragment's alpha: the base colour's, less what transmission lets through.
fn material_alpha(s: MaterialSurface) -> f32 {
    return s.alpha;
}

fn material_sheen_albedo(s: MaterialSurface) -> f32 {
    let sr = clamp(material.coat.z, 0.07, 1.0);
    let grazing = pow(1.0 - s.n_v, 1.0 + 4.0 * (1.0 - sr));
    return 0.1 + 0.6 * grazing + 0.2 * sr;
}

fn material_sheen_scale() -> f32 {
    let sheen = material.sheen.rgb;
    let sr = clamp(material.coat.z, 0.07, 1.0);
    return 1.0 - max(sheen.r, max(sheen.g, sheen.b)) * (0.25 + 0.3 * sr);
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

// A 400 nm thin film's colour: light off its top and bottom adds or cancels
// by wavelength.
fn material_thin_film(n_v: f32, f0: vec3<f32>) -> vec3<f32> {
    let eta = 1.3;
    let cos_t = sqrt(max(1.0 - (1.0 - n_v * n_v) / (eta * eta), 0.0));
    let path = 2.0 * eta * 400.0 * cos_t;
    let film = vec3(0.5) - 0.5 * cos(2.0 * MATERIAL_PI * path / vec3(650.0, 540.0, 450.0));
    let strength = max(max(f0.r, max(f0.g, f0.b)), 0.04);
    return min(film * (strength * 2.0 + 0.1), vec3(1.0));
}
