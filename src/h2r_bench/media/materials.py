"""Display materials of objects and robots in the project page's scenes.

Colors are sRGB; roughness and metalness are Principled BSDF values. Object names come from the sealed task
configuration. Untextured objects get illustrative finishes.
"""

FINISHES = {
    "aria_small": ("292e33", .34, .12), "spatula_red": ("a63832", .46, 0),
    "cuboid": ("ba8862", .53, 0), "cylinder": ("819898", .47, .12),
    "plate": ("e3d4bc", .38, 0), "prism": ("bf9764", .52, 0), "ring": ("9f7954", .35, .4),
    "c12001": ("e4dcc7", .26, 0), "s10021": ("4d7891", .26, 0),
    "cup": ("94b3af", .25, 0), "bowl": ("e9dbbc", .28, 0), "pan": ("494d50", .4, .52),
    "spatula": ("b7895c", .49, 0), "hammer": ("646c72", .36, .55),
    "helmet": ("d3a04e", .34, 0), "glue gun": ("466e86", .4, 0),
    "box": ("bb916a", .64, 0), "kettle": ("8d9a9c", .29, .6), "teapot": ("bdcbbb", .25, 0),
    "knife": ("a4aaae", .27, .83), "roller": ("beb19d", .66, 0),
    "brush": ("ab8055", .53, 0), "ruler": ("ccae79", .48, 0),
}


def object_material(part, resource, dataset, config):
    if resource.get("status") == "textured":
        return {"name": part, "image": resource["image"], "roughness": .47, "metallic": 0}
    if authored := resource.get("display_material"):
        return {"name": part, "rgba": authored["rgba"], "roughness": .13, "metallic": 0,
                "transmission": .92, "basis": authored["basis"]}
    if dataset == "taco":
        names = config["triplet"].strip("()").split(",")
        identity = names[{"tool": 1, "target": 2}[part]].strip()
    elif dataset == "hot3d":
        identity = config["selection"]["target_name"]
    else:
        identity = part
    color, roughness, metallic = FINISHES.get(identity, ("b9b3a3", .52, 0))
    return {"name": identity, "srgb": color, "roughness": roughness, "metallic": metallic,
            "basis": "Illustrative finish for untextured source geometry"}


def robot_material(model, geom):
    """A robot visual geom in the display model's colour: satin shell, matte finger pads."""
    is_pad = model.mesh(model.geom_dataid[geom]).name in ("elastomer", "thumb_elastomer")
    return {"name": "elastomer" if is_pad else "shell", "rgba": model.geom_rgba[geom].tolist(),
            "roughness": .58 if is_pad else .34, "metallic": 0 if is_pad else .45}


def mesh_arrays(model, mesh):
    """Vertices, faces and, when present, texture coordinates of one compiled MuJoCo mesh."""
    def section(array, addr, count):
        start = addr[mesh]
        return array[start:start + count[mesh]]
    result = {
        "vertices": section(model.mesh_vert, model.mesh_vertadr, model.mesh_vertnum),
        "faces": section(model.mesh_face, model.mesh_faceadr, model.mesh_facenum),
    }
    if model.mesh_texcoordadr[mesh] >= 0:
        result["uv"] = section(model.mesh_texcoord, model.mesh_texcoordadr, model.mesh_texcoordnum)
        result["face_uv"] = section(model.mesh_facetexcoord, model.mesh_faceadr, model.mesh_facenum)
    return result
