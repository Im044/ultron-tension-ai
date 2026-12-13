import { useEffect, useMemo, useRef } from 'react';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Bloom, EffectComposer } from '@react-three/postprocessing';
import * as THREE from 'three';
import { SpiderRig } from './SpiderRig';
import { createDewMaterial, createLeafMaterial, createSilkMaterial, createSkyDomeMaterial } from './silkShaders';
import { createLiveWeatherState, lerpWeatherState, WEATHER_PRESETS, type WeatherPresetId } from './weather';
import { buildOrbWeb, findNearestNode, stepWebPhysics, type WebSimulation } from './webPhysics';

export type QualityTier = 'auto' | 'high' | 'med' | 'low';

export interface TensionSceneProps {
  readonly weatherPreset: WeatherPresetId;
  readonly wind: number;
  readonly quality: QualityTier;
  readonly spinNonce: number;
  readonly resetNonce: number;
  readonly aiPhase: 'idle' | 'listening' | 'thinking' | 'speaking';
  readonly audioSignalRef: React.MutableRefObject<{ amplitude: number; wordPulse: number }>;
  readonly onFps: (fps: number) => void;
  readonly onWebStats: (broken: number) => void;
}

/** Procedural bark texture generated on an offscreen canvas (zero external network dependency). */
function createBarkTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 256;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#2d2118';
    ctx.fillRect(0, 0, 128, 256);
    for (let i = 0; i < 240; i++) {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(18, 12, 8, 0.5)' : 'rgba(72, 54, 40, 0.35)';
      ctx.fillRect(Math.random() * 124, Math.random() * 256, 2 + Math.random() * 4, 14 + Math.random() * 38);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 6);
  return tex;
}

function TwigsAndLeaves({ leafMat }: { readonly leafMat: THREE.ShaderMaterial }) {
  const barkMat = useMemo(() => {
    const tex = createBarkTexture();
    return new THREE.MeshStandardMaterial({ map: tex, roughness: 0.92, metalness: 0.02 });
  }, []);

  const twigGeos = useMemo(() => {
    const curves = [
      new THREE.CatmullRomCurve3([new THREE.Vector3(-3.8, 2.9, -0.3), new THREE.Vector3(-2.6, 2.1, -0.15), new THREE.Vector3(-1.8, 2.35, -0.08)]),
      new THREE.CatmullRomCurve3([new THREE.Vector3(3.9, 2.8, 0.2), new THREE.Vector3(2.6, 2.05, 0.12), new THREE.Vector3(1.9, 2.45, 0.04)]),
      new THREE.CatmullRomCurve3([new THREE.Vector3(3.8, -2.7, -0.2), new THREE.Vector3(2.7, -2.0, -0.12), new THREE.Vector3(1.8, -2.35, -0.06)]),
      new THREE.CatmullRomCurve3([new THREE.Vector3(-3.7, -2.6, 0.25), new THREE.Vector3(-2.5, -1.95, 0.15), new THREE.Vector3(-1.7, -2.3, 0.08)]),
    ];
    return curves.map((curve) => new THREE.TubeGeometry(curve, 16, 0.075, 8, false));
  }, []);

  const leaves = useMemo(
    () => [
      { pos: [-2.85, 2.25, -0.1] as [number, number, number], rot: [0.3, 0.4, 0.7] as [number, number, number] },
      { pos: [-2.25, 2.2, -0.04] as [number, number, number], rot: [-0.2, 0.3, -0.5] as [number, number, number] },
      { pos: [2.85, 2.15, 0.1] as [number, number, number], rot: [0.2, -0.4, -0.6] as [number, number, number] },
      { pos: [2.9, -2.1, -0.08] as [number, number, number], rot: [-0.3, -0.2, 0.8] as [number, number, number] },
      { pos: [-2.75, -2.05, 0.1] as [number, number, number], rot: [0.4, 0.2, -0.7] as [number, number, number] },
    ],
    []
  );

  return (
    <group>
      {twigGeos.map((geo, i) => (
        <mesh key={i} geometry={geo} material={barkMat} />
      ))}
      {leaves.map((lf, i) => (
        <mesh key={i} position={lf.pos} rotation={lf.rot} scale={[0.42, 0.85, 1]} material={leafMat}>
          <planeGeometry args={[1, 1, 4, 8]} />
        </mesh>
      ))}
    </group>
  );
}

function AtmosphereParticles({
  count,
  color,
  rainMode,
  wind,
}: {
  readonly count: number;
  readonly color: THREE.Color;
  readonly rainMode: boolean;
  readonly wind: number;
}) {
  const ptsRef = useRef<THREE.Points>(null);
  const positions = useMemo(() => {
    const arr = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      arr[i * 3] = (Math.random() - 0.5) * 14;
      arr[i * 3 + 1] = (Math.random() - 0.5) * 9;
      arr[i * 3 + 2] = (Math.random() - 0.5) * 8 - 1;
    }
    return arr;
  }, [count]);

  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    return g;
  }, [positions]);

  const mat = useMemo(
    () => new THREE.PointsMaterial({ size: 0.045, transparent: true, opacity: 0.65, depthWrite: false, blending: THREE.AdditiveBlending }),
    []
  );

  useFrame((state, dt) => {
    mat.color.copy(color);
    mat.size = rainMode ? 0.035 : 0.055;
    const attr = geo.getAttribute('position') as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    const t = state.clock.elapsedTime;
    for (let i = 0; i < count; i++) {
      const ix = i * 3;
      if (rainMode) {
        arr[ix] += (wind * 1.4 + 0.5) * dt;
        arr[ix + 1] -= 7.5 * dt;
      } else {
        arr[ix] += Math.sin(t * 0.6 + i) * 0.12 * dt + wind * 0.15 * dt;
        arr[ix + 1] += Math.cos(t * 0.4 + i * 1.3) * 0.1 * dt;
      }
      if (arr[ix + 1] < -4.5) arr[ix + 1] = 4.5;
      if (arr[ix + 1] > 4.5) arr[ix + 1] = -4.5;
      if (arr[ix] > 7) arr[ix] = -7;
      if (arr[ix] < -7) arr[ix] = 7;
    }
    attr.needsUpdate = true;
    if (ptsRef.current) ptsRef.current.rotation.z = rainMode ? -0.18 : 0;
  });

  return <points ref={ptsRef} geometry={geo} material={mat} />;
}

function TensionScene({
  weatherPreset,
  wind,
  quality,
  spinNonce,
  resetNonce,
  aiPhase,
  audioSignalRef,
  onFps,
  onWebStats,
}: TensionSceneProps) {
  const { camera, size, scene } = useThree();
  const simRef = useRef<WebSimulation>(buildOrbWeb(0));
  const liveWeather = useRef(createLiveWeatherState(weatherPreset));
  const sunLightRef = useRef<THREE.DirectionalLight>(null);
  const ambientLightRef = useRef<THREE.AmbientLight>(null);
  const dewMeshRef = useRef<THREE.InstancedMesh>(null);
  const controlsRef = useRef<React.ComponentRef<typeof OrbitControls>>(null);

  const skyMat = useMemo(() => createSkyDomeMaterial(), []);
  const silkMat = useMemo(() => createSilkMaterial(), []);
  const dewMat = useMemo(() => createDewMaterial(), []);
  const leafMat = useMemo(() => createLeafMaterial(), []);

  // Keyboard WASD fly state
  const keysRef = useRef<Record<string, boolean>>({});
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      keysRef.current[e.key.toLowerCase()] = true;
    };
    const up = (e: KeyboardEvent) => {
      keysRef.current[e.key.toLowerCase()] = false;
    };
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    return () => {
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
    };
  }, []);

  // Spin / Reset handlers
  const seedRef = useRef(1);
  useEffect(() => {
    if (spinNonce > 0) {
      seedRef.current += 1.37;
      simRef.current = buildOrbWeb(seedRef.current);
      onWebStats(0);
    }
  }, [spinNonce, onWebStats]);

  useEffect(() => {
    if (resetNonce > 0) {
      simRef.current = buildOrbWeb(0);
      camera.position.set(0, 0.2, 5.2);
      controlsRef.current?.target.set(0, 0.2, 0);
      controlsRef.current?.update();
      onWebStats(0);
    }
  }, [resetNonce, camera, onWebStats]);

  // Dynamic Silk Ribbon BufferGeometry (2 triangles = 6 verts per edge)
  const maxEdges = 1200;
  const silkGeo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxEdges * 6 * 3), 3));
    g.setAttribute('aSide', new THREE.BufferAttribute(new Float32Array(maxEdges * 6), 1));
    g.setAttribute('aKind', new THREE.BufferAttribute(new Float32Array(maxEdges * 6), 1));
    g.setDrawRange(0, 0);
    return g;
  }, []);

  const dewGeo = useMemo(() => new THREE.SphereGeometry(1, 10, 10), []);
  const tmpDummy = useMemo(() => new THREE.Object3D(), []);
  const tmpCamDir = useMemo(() => new THREE.Vector3(), []);
  const tmpEdgeDir = useMemo(() => new THREE.Vector3(), []);
  const tmpSide = useMemo(() => new THREE.Vector3(), []);
  const fpsAccum = useRef({ frames: 0, elapsed: 0 });
  const lastBroken = useRef(0);

  useFrame((state, dt) => {
    // FPS counter
    fpsAccum.current.frames++;
    fpsAccum.current.elapsed += dt;
    if (fpsAccum.current.elapsed >= 0.75) {
      onFps(Math.round(fpsAccum.current.frames / fpsAccum.current.elapsed));
      fpsAccum.current.frames = 0;
      fpsAccum.current.elapsed = 0;
    }

    // Smoothly interpolate weather / circadian state
    const lw = liveWeather.current;
    lerpWeatherState(lw, weatherPreset, Math.min(1, dt * 1.6));
    scene.fog = new THREE.FogExp2(lw.fogColor.getHex(), lw.fogDensity);

    if (sunLightRef.current) {
      sunLightRef.current.color.copy(lw.sunColor);
      sunLightRef.current.intensity = lw.sunIntensity;
      sunLightRef.current.position.copy(lw.sunPos);
    }
    if (ambientLightRef.current) {
      ambientLightRef.current.color.copy(lw.ambientColor);
      ambientLightRef.current.intensity = lw.ambientIntensity;
    }

    const sunDir = lw.sunPos.clone().normalize();
    skyMat.uniforms.uTop.value.copy(lw.skyTop);
    skyMat.uniforms.uHorizon.value.copy(lw.skyHorizon);
    skyMat.uniforms.uBottom.value.copy(lw.skyBottom);
    skyMat.uniforms.uSunDir.value.copy(sunDir);
    skyMat.uniforms.uSunColor.value.copy(lw.sunColor);

    const sig = audioSignalRef.current;
    const aiEnergy = aiPhase === 'speaking' || aiPhase === 'listening' ? Math.max(sig.amplitude, sig.wordPulse) : aiPhase === 'thinking' ? 0.25 : 0;

    silkMat.uniforms.uColor.value.copy(lw.silkColor);
    silkMat.uniforms.uSunDir.value.copy(sunDir);
    silkMat.uniforms.uIridescence.value = lw.iridescence;
    silkMat.uniforms.uTime.value = state.clock.elapsedTime;
    silkMat.uniforms.uAiEnergy.value = aiEnergy;

    dewMat.uniforms.uSkyTop.value.copy(lw.skyTop);
    dewMat.uniforms.uSkyBottom.value.copy(lw.skyBottom);
    dewMat.uniforms.uSunColor.value.copy(lw.sunColor);
    dewMat.uniforms.uSunDir.value.copy(sunDir);
    dewMat.uniforms.uAiEnergy.value = aiEnergy;

    leafMat.uniforms.uSunDir.value.copy(sunDir);
    leafMat.uniforms.uBacklightColor.value.copy(lw.sunColor);

    // WASD fly controls
    const keys = keysRef.current;
    const flySpeed = 3.2 * dt;
    if (keys['w']) camera.position.z -= flySpeed;
    if (keys['s']) camera.position.z += flySpeed;
    if (keys['a']) camera.position.x -= flySpeed;
    if (keys['d']) camera.position.x += flySpeed;

    // Step PBD orb-web physics
    const sim = simRef.current;
    stepWebPhysics(sim, {
      dt,
      time: state.clock.elapsedTime,
      wind,
      aiPhase,
      audioAmplitude: sig.amplitude,
      wordPulse: sig.wordPulse,
    });
    if (sim.brokenCount !== lastBroken.current) {
      lastBroken.current = sim.brokenCount;
      onWebStats(sim.brokenCount);
    }

    // Update camera-facing silk ribbon geometry (>=1px screen-space width)
    const posAttr = silkGeo.getAttribute('position') as THREE.BufferAttribute;
    const sideAttr = silkGeo.getAttribute('aSide') as THREE.BufferAttribute;
    const kindAttr = silkGeo.getAttribute('aKind') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const sideArr = sideAttr.array as Float32Array;
    const kindArr = kindAttr.array as Float32Array;

    const pxWorld = (2 * Math.tan((42 * Math.PI) / 360) * camera.position.length()) / Math.max(1, size.height);
    let vertCursor = 0;

    for (let e = 0; e < sim.edges.length && e < maxEdges; e++) {
      const edge = sim.edges[e];
      if (edge.broken) continue;
      const na = sim.nodes[edge.a];
      const nb = sim.nodes[edge.b];

      tmpEdgeDir.set(nb.x - na.x, nb.y - na.y, nb.z - na.z);
      tmpCamDir.set(camera.position.x - na.x, camera.position.y - na.y, camera.position.z - na.z);
      tmpSide.crossVectors(tmpEdgeDir, tmpCamDir).normalize();

      const kindWeight = edge.kind === 'frame' ? 1.0 : edge.kind === 'radial' ? 0.8 : 0.55;
      const halfW = Math.max(pxWorld * 0.75, 0.0038 * kindWeight);
      const sx = tmpSide.x * halfW;
      const sy = tmpSide.y * halfW;
      const sz = tmpSide.z * halfW;

      const pBase = vertCursor * 3;
      // Tri 1: a-, a+, b+
      posArr[pBase] = na.x - sx; posArr[pBase + 1] = na.y - sy; posArr[pBase + 2] = na.z - sz;
      posArr[pBase + 3] = na.x + sx; posArr[pBase + 4] = na.y + sy; posArr[pBase + 5] = na.z + sz;
      posArr[pBase + 6] = nb.x + sx; posArr[pBase + 7] = nb.y + sy; posArr[pBase + 8] = nb.z + sz;
      // Tri 2: a-, b+, b-
      posArr[pBase + 9] = na.x - sx; posArr[pBase + 10] = na.y - sy; posArr[pBase + 11] = na.z - sz;
      posArr[pBase + 12] = nb.x + sx; posArr[pBase + 13] = nb.y + sy; posArr[pBase + 14] = nb.z + sz;
      posArr[pBase + 15] = nb.x - sx; posArr[pBase + 16] = nb.y - sy; posArr[pBase + 17] = nb.z - sz;

      sideArr[vertCursor] = 0; sideArr[vertCursor + 1] = 1; sideArr[vertCursor + 2] = 1;
      sideArr[vertCursor + 3] = 0; sideArr[vertCursor + 4] = 1; sideArr[vertCursor + 5] = 0;

      for (let k = 0; k < 6; k++) kindArr[vertCursor + k] = kindWeight;
      vertCursor += 6;
    }
    posAttr.needsUpdate = true;
    sideAttr.needsUpdate = true;
    kindAttr.needsUpdate = true;
    silkGeo.setDrawRange(0, vertCursor);

    // Update Instanced Dew Beads
    if (dewMeshRef.current) {
      for (let i = 0; i < sim.dewBeads.length; i++) {
        const bead = sim.dewBeads[i];
        const node = sim.nodes[bead.nodeIndex];
        tmpDummy.position.set(node.x, node.y - bead.radius * 0.4, node.z);
        tmpDummy.scale.setScalar(bead.radius * (1 + aiEnergy * 0.25));
        tmpDummy.updateMatrix();
        dewMeshRef.current.setMatrixAt(i, tmpDummy.matrix);
      }
      dewMeshRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  // Pointer pluck handlers
  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    const sim = simRef.current;
    const hit = findNearestNode(sim, e.point, 0.75);
    if (hit !== null) {
      sim.grabbedNode = hit;
      sim.grabTarget.copy(e.point);
      sim.lastPluckPos = e.point.clone();
      sim.lastPluckTime = performance.now() * 0.001;
    }
  };

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    const sim = simRef.current;
    if (sim.grabbedNode !== null) {
      sim.grabTarget.copy(e.point);
    }
  };

  const handlePointerUp = () => {
    const sim = simRef.current;
    if (sim.grabbedNode !== null) {
      sim.lastPluckPos = sim.grabTarget.clone();
      sim.lastPluckTime = performance.now() * 0.001;
      sim.grabbedNode = null;
    }
  };

  const preset = WEATHER_PRESETS[weatherPreset];
  const particleCount = quality === 'low' ? 60 : quality === 'med' ? 140 : 240;

  return (
    <>
      <ambientLight ref={ambientLightRef} intensity={0.8} />
      <directionalLight ref={sunLightRef} position={[5, 5, -5]} intensity={2.2} />
      <mesh material={skyMat}>
        <sphereGeometry args={[28, 24, 16]} />
      </mesh>

      <TwigsAndLeaves leafMat={leafMat} />
      <AtmosphereParticles
        count={particleCount}
        color={liveWeather.current.particleColor}
        rainMode={preset.rainMode}
        wind={wind}
      />

      {/* Invisible pluck plane */}
      <mesh
        position={[0, 0.2, 0]}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerOut={handlePointerUp}
      >
        <planeGeometry args={[10, 8]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>

      <mesh geometry={silkGeo} material={silkMat} frustumCulled={false} />
      <instancedMesh
        ref={dewMeshRef}
        args={[dewGeo, dewMat, simRef.current.dewBeads.length]}
        frustumCulled={false}
      />

      <SpiderRig
        simRef={simRef}
        primaryColor={liveWeather.current.spiderPrimary}
        accentColor={liveWeather.current.spiderAccent}
        aiPhase={aiPhase}
      />

      <OrbitControls
        ref={controlsRef}
        target={[0, 0.2, 0]}
        enableDamping
        dampingFactor={0.07}
        minDistance={2.2}
        maxDistance={9.5}
      />

      {quality !== 'low' && (
        <EffectComposer>
          <Bloom mipmapBlur luminanceThreshold={0.55} intensity={quality === 'med' ? 0.35 : 0.6} />
        </EffectComposer>
      )}
    </>
  );
}

export function TensionCanvas(props: TensionSceneProps) {
  const dpr: [number, number] = props.quality === 'low' ? [1, 1] : props.quality === 'med' ? [1, 1.5] : [1, 2];
  return (
    <div className="tension-canvas-wrap" aria-hidden="true">
      <Canvas camera={{ position: [0, 0.2, 5.2], fov: 42 }} dpr={dpr} gl={{ antialias: props.quality !== 'low', alpha: false }}>
        <TensionScene {...props} />
      </Canvas>
    </div>
  );
}
