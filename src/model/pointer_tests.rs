use super::*;

#[test]
fn node_material_and_light_pointers_are_read() {
    assert_eq!(parse("/nodes/3/rotation"), Some((3, Target::Rotation)));
    assert_eq!(
        parse("/nodes/0/extensions/KHR_node_visibility/visible"),
        Some((0, Target::Visible))
    );
    assert_eq!(
        parse("/materials/2/pbrMetallicRoughness/baseColorFactor"),
        Some((2, Target::Material(MaterialProperty::BaseColor)))
    );
    assert_eq!(
        parse("/materials/1/emissiveTexture/extensions/KHR_texture_transform/offset"),
        Some((
            1,
            Target::Material(MaterialProperty::TextureOffset(TextureSlot::Emissive))
        ))
    );
    assert_eq!(
        parse("/extensions/KHR_lights_punctual/lights/4/spot/outerConeAngle"),
        Some((4, Target::Light(LightProperty::OuterCone)))
    );
}

#[test]
fn unknown_or_broken_pointers_are_not() {
    assert_eq!(parse("nodes/0/rotation"), None);
    assert_eq!(parse("/nodes/x/rotation"), None);
    assert_eq!(parse("/cameras/0/perspective/yfov"), None);
    assert_eq!(
        parse("/materials/0/extensions/KHR_materials_volume/thicknessTexture/extensions/KHR_texture_transform/offset"),
        None
    );
}
