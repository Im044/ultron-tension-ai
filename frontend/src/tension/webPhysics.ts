import * as THREE from 'three';

export type ThreadKind = 'frame' | 'radial' | 'hub' | 'spiral';

export interface WebNode {
  x: number;
  y: number;
  z: number;
  px: number;
  py: number;
  pz: number;
  restX: number;
  restY: number;
  restZ: number;
  pinned: boolean;
  mass: number;
  kind: ThreadKind;
  radialIndex: number;
  ringIndex: number;
}

export interface WebEdge {
  a: number;
  b: number;
  restLen: number;
  stiffness: number;
  snapRatio: number;
  kind: ThreadKind;
  broken: boolean;
}

export interface DewBead {
  nodeIndex: number;
  radius: number;
}

export interface WebSimulation {
  nodes: WebNode[];
  edges: WebEdge[];
  dewBeads: DewBead[];
  hubIndex: number;
  grabbedNode: number | null;
  grabTarget: THREE.Vector3;
  lastPluckPos: THREE.Vector3 | null;
  lastPluckTime: number;
  brokenCount: number;
}

const SPOKES = 22;
const SPIRAL_RINGS = 16;
const HUB_RINGS = 3;

/** Build an authentic asymmetric garden-spider orb web (wider below the hub) with dew droplets. */
export function buildOrbWeb(seedOffset = 0): WebSimulation {
  const nodes: WebNode[] = [];
  const edges: WebEdge[] = [];
  const dewBeads: DewBead[] = [];

  const addNode = (
    x: number,
    y: number,
    z: number,
    pinned: boolean,
    mass: number,
    kind: ThreadKind,
    radialIndex: number,
    ringIndex: number
  ): number => {
    const idx = nodes.length;
    nodes.push({
      x,
      y,
      z,
      px: x,
      py: y,
      pz: z,
      restX: x,
      restY: y,
      restZ: z,
      pinned,
      mass,
      kind,
      radialIndex,
      ringIndex,
    });
    return idx;
  };

  const addEdge = (a: number, b: number, stiffness: number, snapRatio: number, kind: ThreadKind) => {
    const na = nodes[a];
    const nb = nodes[b];
    const dist = Math.hypot(na.x - nb.x, na.y - nb.y, na.z - nb.z);
    edges.push({ a, b, restLen: Math.max(0.02, dist), stiffness, snapRatio, kind, broken: false });
  };

  // Central hub slightly above geometric center so lower web has room for asymmetric spiral
  const hubY = 0.25;
  const hubIndex = addNode(0, hubY, 0, false, 1.4, 'hub', -1, 0);

  // 4 outer twig anchor points
  const anchors: [number, number, number][] = [
    [-3.6, 2.75, -0.2],
    [3.55, 2.65, 0.18],
    [3.7, -2.7, -0.15],
    [-3.5, -2.65, 0.2],
  ];
  const anchorIndices = anchors.map(([ax, ay, az], idx) => addNode(ax, ay, az, true, 10, 'frame', idx, 99));
  for (let i = 0; i < anchorIndices.length; i++) {
    addEdge(anchorIndices[i], anchorIndices[(i + 1) % anchorIndices.length], 0.96, 2.8, 'frame');
  }

  // Build radial spokes + rings
  const totalRings = HUB_RINGS + SPIRAL_RINGS;
  const grid: number[][] = [];

  for (let r = 1; r <= totalRings; r++) {
    const ring: number[] = [];
    const t = r / totalRings;
    const isHub = r <= HUB_RINGS;
    const baseR = isHub ? 0.1 + (r / HUB_RINGS) * 0.28 : 0.42 + Math.pow((r - HUB_RINGS) / SPIRAL_RINGS, 1.08) * 2.42;

    for (let s = 0; s < SPOKES; s++) {
      const angle = (s / SPOKES) * Math.PI * 2 + seedOffset * 0.15;
      // Asymmetric orb web: wider below the hub (sin(angle) < 0)
      const downBias = Math.sin(angle) < 0 ? 1.16 : 0.92;
      const jitter = Math.sin(s * 3.1 + r * 1.7 + seedOffset) * 0.025;
      const radius = baseR * downBias + jitter;
      const x = Math.cos(angle) * radius;
      const y = hubY + Math.sin(angle) * radius;
      const z = Math.sin(angle * 2 + r * 0.4) * 0.025;

      const pinned = r === totalRings && (s % 5 === 0 || s === 2 || s === 8 || s === 14 || s === 19);
      const kind: ThreadKind = isHub ? 'hub' : r === totalRings ? 'frame' : 'spiral';
      const hasDew = !isHub && !pinned && ((r * 7 + s * 13 + Math.round(seedOffset * 10)) % 5 === 0);
      const mass = hasDew ? 1.45 : isHub ? 0.9 : 1.0;

      const idx = addNode(x, y, z, pinned, mass, kind, s, r);
      ring.push(idx);
      if (hasDew) {
        dewBeads.push({ nodeIndex: idx, radius: 0.018 + ((r + s) % 3) * 0.008 });
      }

      if (pinned) {
        // Tie outer pinned spoke nodes to nearest frame anchor
        let bestAnchor = anchorIndices[0];
        let bestD = Infinity;
        for (const aIdx of anchorIndices) {
          const an = nodes[aIdx];
          const d = Math.hypot(an.x - x, an.y - y, an.z - z);
          if (d < bestD) {
            bestD = d;
            bestAnchor = aIdx;
          }
        }
        addEdge(idx, bestAnchor, 0.94, 2.6, 'frame');
      }
    }
    grid.push(ring);
  }

  // Connect radial spokes from hub outward
  for (let s = 0; s < SPOKES; s++) {
    addEdge(hubIndex, grid[0][s], 0.95, 2.5, 'radial');
    for (let r = 0; r < totalRings - 1; r++) {
      addEdge(grid[r][s], grid[r + 1][s], 0.92, 2.35, 'radial');
    }
  }

  // Connect hub mesh + sticky spiral
  for (let r = 0; r < totalRings; r++) {
    const isHub = r < HUB_RINGS;
    const isOuter = r === totalRings - 1;
    const kind: ThreadKind = isHub ? 'hub' : isOuter ? 'frame' : 'spiral';
    const stiffness = isHub ? 0.9 : isOuter ? 0.95 : 0.72;
    const snapRatio = isOuter ? 2.6 : isHub ? 2.4 : 2.15;
    for (let s = 0; s < SPOKES; s++) {
      const nextS = (s + 1) % SPOKES;
      // Spiral steps outward slightly on the wrap seam
      const nextR = !isHub && !isOuter && nextS === 0 ? r + 1 : r;
      addEdge(grid[r][s], grid[nextR][nextS], stiffness, snapRatio, kind);
    }
  }

  return {
    nodes,
    edges,
    dewBeads,
    hubIndex,
    grabbedNode: null,
    grabTarget: new THREE.Vector3(),
    lastPluckPos: null,
    lastPluckTime: -10,
    brokenCount: 0,
  };
}

export interface PhysicsStepOptions {
  dt: number;
  time: number;
  wind: number;
  aiPhase: 'idle' | 'listening' | 'thinking' | 'speaking';
  audioAmplitude: number;
  wordPulse: number;
}

/** Step PBD web physics with 2 substeps per frame, wind sway, AI audio plucks, and tension snapping. */
export function stepWebPhysics(sim: WebSimulation, opts: PhysicsStepOptions): void {
  const { nodes, edges } = sim;
  const substeps = 2;
  const dt = Math.min(opts.dt, 0.033) / substeps;
  const damping = 0.968;

  for (let step = 0; step < substeps; step++) {
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      if (n.pinned) continue;

      if (sim.grabbedNode === i) {
        n.x = sim.grabTarget.x;
        n.y = sim.grabTarget.y;
        n.z = sim.grabTarget.z;
        n.px = n.x;
        n.py = n.y;
        n.pz = n.z;
        continue;
      }

      const vx = (n.x - n.px) * damping;
      const vy = (n.y - n.py) * damping;
      const vz = (n.z - n.pz) * damping;

      n.px = n.x;
      n.py = n.y;
      n.pz = n.z;

      // Gravity sag weighted by dew mass + subtle wind gust
      const windWave =
        Math.sin(opts.time * 1.6 + n.x * 0.9 + n.y * 0.5) * 0.45 +
        Math.cos(opts.time * 2.9 + n.y * 1.1) * 0.25;
      const windForceZ = windWave * opts.wind * 0.35;
      const windForceX = Math.sin(opts.time * 0.9 + n.y * 0.6) * opts.wind * 0.14;
      const gravityY = -0.22 * n.mass;

      // AI voice / state micro-impulses
      let aiZ = 0;
      const radialDist = Math.hypot(n.restX, n.restY - 0.25);
      if (opts.aiPhase === 'listening' && opts.audioAmplitude > 0.05) {
        aiZ = Math.sin(radialDist * 4.5 - opts.time * 11) * opts.audioAmplitude * 0.48;
      } else if (opts.aiPhase === 'thinking') {
        aiZ = Math.sin(n.radialIndex * 1.7 + opts.time * 14) * 0.07;
      } else if (opts.aiPhase === 'speaking') {
        const energy = Math.max(opts.audioAmplitude, opts.wordPulse * 0.9);
        aiZ = Math.sin(radialDist * 5.2 - opts.time * 16) * energy * 0.65;
      }

      // Gentle anchor spring toward rest shape so unpinned outer edges don't drift
      const anchorK = n.kind === 'frame' ? 0.8 : 0.12;
      const ax = windForceX + (n.restX - n.x) * anchorK;
      const ay = gravityY + (n.restY - n.y) * anchorK;
      const az = windForceZ + aiZ + (n.restZ - n.z) * anchorK;

      n.x += vx + ax * dt * dt * 12;
      n.y += vy + ay * dt * dt * 12;
      n.z += vz + az * dt * dt * 12;
    }

    // Distance constraints + tension snapping
    for (let e = 0; e < edges.length; e++) {
      const edge = edges[e];
      if (edge.broken) continue;

      const na = nodes[edge.a];
      const nb = nodes[edge.b];
      const dx = nb.x - na.x;
      const dy = nb.y - na.y;
      const dz = nb.z - na.z;
      const dist = Math.hypot(dx, dy, dz) || 1e-6;

      // Only snap when actively pulled by user beyond tension threshold
      if (sim.grabbedNode !== null && (edge.a === sim.grabbedNode || edge.b === sim.grabbedNode)) {
        if (dist > edge.restLen * edge.snapRatio) {
          edge.broken = true;
          sim.brokenCount++;
          continue;
        }
      }

      const diff = ((dist - edge.restLen) / dist) * edge.stiffness;
      const wa = na.pinned || sim.grabbedNode === edge.a ? 0 : 1 / na.mass;
      const wb = nb.pinned || sim.grabbedNode === edge.b ? 0 : 1 / nb.mass;
      const wSum = wa + wb;
      if (wSum <= 0) continue;

      const corrX = dx * diff;
      const corrY = dy * diff;
      const corrZ = dz * diff;
      na.x += corrX * (wa / wSum);
      na.y += corrY * (wa / wSum);
      na.z += corrZ * (wa / wSum);
      nb.x -= corrX * (wb / wSum);
      nb.y -= corrY * (wb / wSum);
      nb.z -= corrZ * (wb / wSum);
    }
  }
}

export function findNearestNode(sim: WebSimulation, point: THREE.Vector3, maxDist = 0.55): number | null {
  let best: number | null = null;
  let bestD = maxDist;
  for (let i = 0; i < sim.nodes.length; i++) {
    const n = sim.nodes[i];
    if (n.pinned) continue;
    const d = Math.hypot(n.x - point.x, n.y - point.y, n.z - point.z);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}
