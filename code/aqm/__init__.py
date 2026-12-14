"""aqm: UAV-swarm air-quality attribution — physics, sensing, inversion, bounds.

Modules
-------
dispersion  : inversion operator (3D Gaussian puff, ground/mixing-height reflection)
fv3d        : ground-truth generator (3D finite-volume advection-diffusion)
sensing     : low-cost sensor measurement model (gain(RH), drift, heteroscedastic noise)
calibration : fitting the measurement model to co-location / rotor-wash data
inversion   : convex physics-prior inversion (Eq. (19))
metrics     : OSPA, precision/recall, strength error
crb         : Cramer-Rao and misspecified Cramer-Rao bounds
"""
__version__ = "0.1.0"
