export const MVTEC_TEXTURES = [
  { id: 'carpet', name: 'Carpet', type: 'texture', icon: '🧶', description: 'Woven fabric surface anomaly inspection' },
  { id: 'grid', name: 'Grid', type: 'texture', icon: '🔲', description: 'Mesh and wire grid structural regularity' },
  { id: 'leather', name: 'Leather', type: 'texture', icon: '👜', description: 'Grain pattern and surface tear inspection' },
  { id: 'tile', name: 'Tile', type: 'texture', icon: '🪟', description: 'Ceramic surface crack and discoloration' },
  { id: 'wood', name: 'Wood', type: 'texture', icon: '🪵', description: 'Natural grain integrity and blemish detection' },
];

export const MVTEC_OBJECTS = [
  { id: 'bottle', name: 'Bottle', type: 'object', icon: '🍾', description: 'Glass/plastic wall flaw and contamination' },
  { id: 'cable', name: 'Cable', type: 'object', icon: '🔌', description: 'Insulation damage, cut and bent wire defects' },
  { id: 'capsule', name: 'Capsule', type: 'object', icon: '💊', description: 'Pharmaceutical shell deformation & scratches' },
  { id: 'hazelnut', name: 'Hazelnut', type: 'object', icon: '🌰', description: 'Organic surface crack and hole inspection' },
  { id: 'metal_nut', name: 'Metal Nut', type: 'object', icon: '🔩', description: 'Thread defect, scratch and shape anomaly' },
  { id: 'pill', name: 'Pill', type: 'object', icon: '💉', description: 'Surface imprint, color spot, and break detection' },
  { id: 'screw', name: 'Screw', type: 'object', icon: '🪛', description: 'Thread deformation, missing head inspection' },
  { id: 'toothbrush', name: 'Toothbrush', type: 'object', icon: '🪥', description: 'Bristle uniformity and handle defect analysis' },
  { id: 'transistor', name: 'Transistor', type: 'object', icon: '🔧', description: 'Lead bend, damaged casing, and misplacement' },
  { id: 'zipper', name: 'Zipper', type: 'object', icon: '🧵', description: 'Teeth missing, fabric fray, and slider defect' },
];

export const ALL_CATEGORIES = [...MVTEC_TEXTURES, ...MVTEC_OBJECTS];

export const MODEL_OPTIONS = [
  {
    id: 'patchcore',
    name: 'PatchCore Anomaly Detector',
    shortName: 'PatchCore',
    badge: 'Primary',
    badgeColor: 'blue',
    description: 'Feature extractor with coreset memory bank. High sensitivity to local surface defects.',
    available: true,
  },
  {
    id: 'autoencoder',
    name: 'Convolutional Autoencoder',
    shortName: 'Autoencoder',
    badge: 'Secondary',
    badgeColor: 'violet',
    description: 'Deep encoder-decoder architecture detecting defects via high reconstruction error.',
    available: false,
  },
];

// Actual trained model ROC-AUC scores from evaluation CSV files
export const IMAGE_AUC_SCORES = {
  bottle: 1.0, cable: 0.8902, capsule: 0.8903, carpet: 0.9783,
  grid: 0.8329, hazelnut: 0.9996, leather: 0.9983, metal_nut: 0.9550,
  pill: 0.8903, screw: 0.5893, tile: 0.9585, toothbrush: 0.9000,
  transistor: 0.9392, wood: 0.9825, zipper: 0.8816,
};

export const PIXEL_AUC_SCORES = {
  bottle: 0.9741, cable: 0.9432, capsule: 0.9639, carpet: 0.9764,
  grid: 0.9483, hazelnut: 0.9649, leather: 0.9918, metal_nut: 0.8826,
  pill: 0.8991, screw: 0.9605, tile: 0.8303, toothbrush: 0.9714,
  transistor: 0.8165, wood: 0.9143, zipper: 0.9282,
};

// Active category-selective scoring policies (mirrors backend/app/calibrated_thresholds.py)
export const CATEGORY_SCORING_MODES = {
  // 6 Centered Objects: Border-Masked Top-5
  bottle: 'border_masked_topk',
  capsule: 'border_masked_topk',
  hazelnut: 'border_masked_topk',
  metal_nut: 'border_masked_topk',
  pill: 'border_masked_topk',
  toothbrush: 'border_masked_topk',
  // 5 Surface Textures: Original Unmasked Max-Patch
  carpet: 'original',
  grid: 'original',
  leather: 'original',
  tile: 'original',
  wood: 'original',
  // 4 Edge-Reaching Objects: Original Unmasked Max-Patch
  cable: 'original',
  screw: 'original',
  transistor: 'original',
  zipper: 'original',
};

// Active calibrated decision thresholds matching backend get_calibrated_threshold(cat, mode='auto')
export const CATEGORY_THRESHOLDS = {
  carpet: 14.54, grid: 20.25, leather: 17.70, tile: 21.25, wood: 22.11,
  bottle: 17.82, cable: 25.81, capsule: 22.57, hazelnut: 30.55, metal_nut: 27.59,
  pill: 24.28, screw: 32.55, toothbrush: 19.50, transistor: 29.53, zipper: 15.13,
};
