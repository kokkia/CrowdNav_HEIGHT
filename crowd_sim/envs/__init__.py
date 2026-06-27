from .crowd_sim import CrowdSim
from .crowd_sim_var_human import CrowdSimVarNum


def __getattr__(name):
    if name == "CrowdSim3DTB":
        from .crowd_sim_tb2 import CrowdSim3DTB
        return CrowdSim3DTB
    if name == "CrowdSim3DTbObs":
        from .crowd_sim_tb2_obs import CrowdSim3DTbObs
        return CrowdSim3DTbObs
    if name == "CrowdSim3DTB_Sim2real":
        from .crowd_sim_tb2_sim2real import CrowdSim3DTB_Sim2real
        return CrowdSim3DTB_Sim2real
    if name == "CrowdSim3DTbObsHie":
        from .crowd_sim_tb2_obs_hierarchy import CrowdSim3DTbObsHie
        return CrowdSim3DTbObsHie
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
