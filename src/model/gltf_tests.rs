use super::super::tests::fixture;
use super::super::*;
use std::path::Path;

#[test]
fn gltf_and_glb_read_the_same_scene() {
    let a = Model::load(&fixture("animated.gltf")).unwrap();
    let b = Model::load(&fixture("animated.glb")).unwrap();
    assert_eq!(a.stats(), b.stats());
    assert_eq!(a.format(), Format::Gltf);
    assert_eq!(b.format(), Format::Glb);
    let stats = a.stats();
    assert_eq!(
        (
            stats.vertices,
            stats.triangles,
            stats.materials,
            stats.animations
        ),
        (3, 1, 1, 1)
    );
    assert_eq!(a.materials()[0].name(), "orange");
    assert_eq!(a.materials()[0].base_color(), [1.0, 0.5, 0.0, 1.0]);
    assert_eq!(a.animations()[0].name(), "slide");
    assert_eq!(a.animations()[0].duration(), 1.0);
    assert_eq!(a.nodes().len(), 2);
    assert_eq!(a.nodes()[1].parent(), Some(0));
    assert_eq!(a.parts()[0].node(), Some(1));
}

#[test]
fn a_gltf_naming_an_outside_buffer_needs_its_folder() {
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh.bin","byteLength":4}]}"#;
    let missing = LoadError::Missing("mesh.bin".into());
    for base in [None, Some(Path::new("/nonexistent"))] {
        let error = Model::from_bytes(json.as_bytes(), Format::Gltf, base).unwrap_err();
        assert_eq!(error, missing);
    }
    assert_eq!(
        missing.to_string(),
        "it needs mesh.bin, which is not beside it"
    );
}

#[test]
fn a_gltf_says_which_textures_are_not_beside_it() {
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA","byteLength":36}],
      "bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
      "images":[{"uri":"my%20skin.png"}],"textures":[{"source":0}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]}"#;
    let model = Model::from_bytes(json.as_bytes(), Format::Gltf, None).unwrap();
    assert_eq!(model.missing(), ["my skin.png"]);
    assert_eq!(model.stats().triangles, 1);
}

#[test]
fn strips_and_fans_become_triangles() {
    assert_eq!(super::strip(&[0, 1, 2, 3]), vec![0, 1, 2, 2, 1, 3]);
    assert_eq!(super::fan(&[0, 1, 2, 3]), vec![0, 1, 2, 0, 2, 3]);
    assert!(super::strip(&[0, 1]).is_empty());
}

#[test]
fn a_file_needing_an_unknown_extension_says_so() {
    let json = r#"{"asset":{"version":"2.0"},"extensionsUsed":["EXT_future"],"extensionsRequired":["EXT_future"]}"#;
    let error = Model::from_bytes(json.as_bytes(), Format::Gltf, None).unwrap_err();
    assert_eq!(error, LoadError::Unsupported("EXT_future".into()));
    assert!(error.to_string().contains("can't show yet"));
}

#[test]
fn a_damaged_draco_mesh_is_an_error_not_a_crash() {
    let json = r#"{"asset":{"version":"2.0"},"extensionsUsed":["KHR_draco_mesh_compression"],"extensionsRequired":["KHR_draco_mesh_compression"],
      "buffers":[{"uri":"data:application/octet-stream;base64,AAAAAAAAAAA=","byteLength":8}],"bufferViews":[{"buffer":0,"byteLength":8}],
      "accessors":[{"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,1]}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}],
      "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]}"#;
    let error = Model::from_bytes(json.as_bytes(), Format::Gltf, None).unwrap_err();
    assert!(error.to_string().contains("Draco"), "{error}");
}

#[test]
fn quantized_coloured_textured_instanced_parts_read() {
    let model = Model::load(&fixture("features.gltf")).unwrap();
    // Two instances of the shown node; the hidden node is left out.
    assert_eq!(model.parts().len(), 2);
    let moved = model.part_transforms(None)[1].transform_point3(glam::Vec3::ZERO);
    assert_eq!(moved, glam::Vec3::new(5.0, 0.0, 0.0));
    let part = &model.parts()[0];
    let corners: Vec<[f32; 3]> = part.mesh().vertices().iter().map(|v| v.pos).collect();
    assert_eq!(corners, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!(part.colors().unwrap()[1], [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(part.texcoords(0).unwrap()[2], [0.0, 1.0]);

    let material = &model.materials()[0];
    assert_eq!(material.alpha_mode(), AlphaMode::Mask(0.3));
    assert_eq!(material.emissive(), [0.2, 0.4, 0.6]);
    let texture = material.base_color_texture().unwrap();
    assert_eq!(texture.map([0.0, 0.0]), [0.5, 0.0]);
    assert_eq!(texture.wrap(), [Wrap::ClampToEdge, Wrap::Repeat]);
    let image = &model.images()[texture.image()];
    assert_eq!((image.width(), image.height()), (2, 1));
    // Its emissive pointer animation is read.
    assert!(model.unsupported().is_empty(), "{:?}", model.unsupported());
    assert_eq!(model.animations()[0].channels().len(), 1);
}

#[test]
fn skins_and_morph_targets_bend_the_mesh() {
    let model = Model::load(&fixture("skinned.gltf")).unwrap();
    let posed = model.posed_mesh(0, None).unwrap();
    // The joint lifts it by 2, the morph target at half weight pushes it out
    // by 0.5, and the skinned node's own translation is ignored.
    assert_eq!(posed.vertices()[1].pos, [1.0, 2.0, 0.5]);
    let b = model.bounds();
    assert!(
        (b.size().x - 1.0).abs() < 1e-5 && (b.center().y - 2.5).abs() < 1e-5,
        "{b:?}"
    );
}
