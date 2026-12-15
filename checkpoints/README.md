# Paper Checkpoints (PxD-MD-World)

Trained model checkpoints accompanying *Don't Open the Box: Evolving Matter in Latent Space with Self-Consistent Electro-Atomic World Models* (Sections IV and VII).
Non-adiabatic laser-heating simulations (Section V, MDEF/TTM-MD) run zero-shot on frozen EquiformerV3 (omat24_gradient.pt) without separately trained weights.

| Checkpoint | Size | SHA-256 | Description |
| :--- | ---: | :--- | :--- |
| PxD-LatentMD-v0.2.0-H3S-residual.pt | 0.16 MB | ef12e9c67ba5f192b83117eeb2016810f10848f71d58ca3903601d7918a5c436 | PxD-LatentMD v0.2.0 H3S (175 GPa) anchored residual potential |
| PxD-LatentMD-v0.2.0-H3S-oracle-nve.pt | 0.31 MB | 39d7aebe9c87640c9cdf06433c45293f33517e40a963d444e10a60836c773b77 | PxD-LatentMD v0.2.0 H3S oracle-matched NVE checkpoint |
| PxD-LatentMD-Hyd81-residual.pt | 0.05 MB | 3e49ce4bbe1e63d54ec73d5cd2972b2e6b9810ac485ec0422c368318acf0827c | PxD-LatentMD Hyd81 baseline residual potential |
| PxD-LatentMD-MgO-residual.pt | 0.05 MB | 66c22e36b55f676e68b5ff6d14c5a2d005d00af12fb7f157c66434be864f5de8 | Ambient 300-900 K rocksalt MgO anchored residual potential |
| PxD-LatentMD-GaN-residual.pt | 0.05 MB | 62eb84052de33ee28bd050c44338a0fecf5a5fc62ed90a0ac63f953c5ef661a6 | Ambient 300-900 K wurtzite GaN anchored residual potential |
| CS-LWM-He4-2D.pt | 1.63 MB | f3bbd5f961ca1a03c7b3f075e1850200884e7dcd360b720a3576635b8e366fed | CS-LWM 2D superfluid 4He U(1)-equivariant spectral propagator |
| CS-LWM-He4-3D.pt | 6.62 MB | 06620e9d406303b8d276a968cccbbd332f2148a4fec5ce3e9f52e575295f26da | CS-LWM 3D superfluid 4He U(1)-equivariant spectral propagator |
