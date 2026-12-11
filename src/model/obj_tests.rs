use super::super::tests::fixture;
use super::super::*;

#[test]
fn obj_reads_its_mtl_beside_it() {
    let model = Model::load(&fixture("cube.obj")).unwrap();
    let names: Vec<&str> = model.materials().iter().map(ModelMaterial::name).collect();
    assert_eq!(names, ["grey", "red"]);
    assert!(model.materials()[1].roughness() < model.materials()[0].roughness());
    let red = model
        .parts()
        .iter()
        .find(|p| p.material() == Some(1))
        .unwrap();
    assert_eq!(red.mesh().vertex_count(), 6);
}

#[test]
fn obj_without_its_folder_is_grey() {
    let bytes = std::fs::read(fixture("cube.obj")).unwrap();
    let model = Model::from_bytes(&bytes, Format::Obj, None).unwrap();
    assert_eq!(model.stats().triangles, 12);
    assert!(model.parts().iter().all(|p| p.material().is_none()));
}

#[test]
fn obj_quads_with_negative_indices_keep_colours_and_texture() {
    let model = Model::load(&fixture("textured.obj")).unwrap();
    let part = &model.parts()[0];
    assert_eq!(model.stats().triangles, 2);
    assert_eq!(part.colors().unwrap()[0], [1.0, 0.0, 0.0, 1.0]);
    let texture = model.materials()[0].base_color_texture().unwrap();
    assert_eq!(model.images()[texture.image()].width(), 2);
    // OBJ's V runs up, so V = 0 reads the picture's bottom row.
    assert_eq!(texture.map([0.0, 0.0]), [0.0, 1.0]);
    assert!(model.unsupported().is_empty());
}
