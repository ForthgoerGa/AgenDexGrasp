"""Enable reports on a private, unconnected stage, never on the live robot."""


def report_hand(stage):
    from scene import PhysxSchema

    for name in stage.names:
        prim = stage.stage.GetPrimAtPath(f"/World/Robot/{name}")
        if not prim.IsValid():
            raise ValueError(name)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
