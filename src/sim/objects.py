"""Loose workbench boxes shared with drawer retrieval. The sponge uses the lift XML."""

# Half extents in metres, mass in kg and RGB.
OBJECTS = {
    "brick": ((.026, .016, .014), .018, (.85, .17, .11)),
    "block": ((.018, .018, .018), .025, (.10, .36, .86)),
    "eraser": ((.024, .012, .010), .014, (.88, .43, .69)),
}


def configure_box(geom, name):
    half, mass, rgb = OBJECTS[name]
    geom.size = half
    geom.mass = mass
    geom.rgba = [*rgb, 1]
    geom.friction = [1.2, .01, .001]
    geom.condim = 6
    geom.solref = [.01, 1]
