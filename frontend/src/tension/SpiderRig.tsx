import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { WebSimulation } from './webPhysics';

interface SpiderRigProps {
  readonly simRef: React.MutableRefObject<WebSimulation>;
  readonly primaryColor: THREE.Color;
  readonly accentColor: THREE.Color;
  readonly aiPhase: 'idle' | 'listening' | 'thinking' | 'speaking';
}

const LEG_COUNT = 8;
const SEGMENTS_PER_LEG = 6;

const LEG_ANGLES = [
  Math.PI * 0.22,
  Math.PI * 0.42,
  Math.PI * 0.62,
  Math.PI * 0.82,
  -Math.PI * 0.22,
  -Math.PI * 0.42,
  -Math.PI * 0.62,
  -Math.PI * 0.82,
];

/** Procedural 8-legged orb-weaver with 6-segment IK legs & alternating tetrapod gait. */
export function SpiderRig({ simRef, primaryColor, accentColor, aiPhase }: SpiderRigProps) {
  const rootRef = useRef<THREE.Group>(null);
  const bodyPos = useRef(new THREE.Vector3(0, 0.25, 0.03));
  const bodyMat = useMemo(() => new THREE.MeshStandardMaterial({ color: '#5c3c24', roughness: 0.42, metalness: 0.1 }), []);
  const accentMat = useMemo(() => new THREE.MeshStandardMaterial({ color: '#d99a5b', roughness: 0.35, metalness: 0.15 }), []);

  // Pre-allocate 8 legs x 6 segments
  const segRefs = useRef<(THREE.Mesh | null)[][]>(
    Array.from({ length: LEG_COUNT }, () => Array.from({ length: SEGMENTS_PER_LEG }, () => null))
  );

  const upVec = useMemo(() => new THREE.Vector3(0, 1, 0), []);
  const tmpStart = useMemo(() => new THREE.Vector3(), []);
  const tmpEnd = useMemo(() => new THREE.Vector3(), []);
  const tmpDir = useMemo(() => new THREE.Vector3(), []);
  const tmpMid = useMemo(() => new THREE.Vector3(), []);
  const tmpTarget = useMemo(() => new THREE.Vector3(), []);
  const tmpKnee = useMemo(() => new THREE.Vector3(), []);

  useFrame((state, dt) => {
    bodyMat.color.copy(primaryColor);
    accentMat.color.copy(accentColor);

    const sim = simRef.current;
    const hub = sim.nodes[sim.hubIndex];
    const t = state.clock.elapsedTime;

    // Decide spider target: scurry toward recent pluck, otherwise rest head-down at hub
    const recentlyPlucked = sim.lastPluckPos !== null && t - sim.lastPluckTime < 3.2;
    const goalX = recentlyPlucked && sim.lastPluckPos ? sim.lastPluckPos.x : hub.x;
    const goalY = recentlyPlucked && sim.lastPluckPos ? sim.lastPluckPos.y : hub.y;
    const goalZ = (recentlyPlucked && sim.lastPluckPos ? sim.lastPluckPos.z : hub.z) + 0.035;

    const distToGoal = Math.hypot(goalX - bodyPos.current.x, goalY - bodyPos.current.y);
    const speed = recentlyPlucked ? 3.2 : 1.5;
    const alpha = Math.min(1, dt * speed);
    bodyPos.current.x += (goalX - bodyPos.current.x) * alpha;
    bodyPos.current.y += (goalY - bodyPos.current.y) * alpha;
    bodyPos.current.z += (goalZ - bodyPos.current.z) * alpha;

    if (rootRef.current) {
      rootRef.current.position.copy(bodyPos.current);
      // Rest head-down (-Math.PI/2) at hub; orient toward movement when running
      const desiredRotZ =
        distToGoal > 0.08
          ? Math.atan2(goalY - bodyPos.current.y, goalX - bodyPos.current.x) - Math.PI * 0.5
          : Math.PI + (aiPhase === 'thinking' ? Math.sin(t * 7) * 0.09 : 0);
      rootRef.current.rotation.z += (desiredRotZ - rootRef.current.rotation.z) * Math.min(1, dt * 8);
    }

    const moving = distToGoal > 0.04;
    const gaitSpeed = moving ? 16 : aiPhase === 'speaking' ? 7 : 1.5;

    // Solve 6-segment IK per leg in local space of rootRef
    for (let l = 0; l < LEG_COUNT; l++) {
      const baseAngle = LEG_ANGLES[l];
      // Alternating tetrapod gait phase: (0,2,5,7) vs (1,3,4,6)
      const tetrapodGroup = (l < 4 ? l % 2 : (l + 1) % 2) * Math.PI;
      const stride = moving ? Math.sin(t * gaitSpeed + tetrapodGroup) * 0.065 : 0;
      const lift = moving ? Math.max(0, Math.cos(t * gaitSpeed + tetrapodGroup)) * 0.045 : 0;

      const reach = l % 4 === 0 || l % 4 === 3 ? 0.34 : 0.29;
      const coxaX = Math.cos(baseAngle) * 0.04;
      const coxaY = Math.sin(baseAngle) * 0.04;
      const footX = Math.cos(baseAngle) * reach + stride * Math.cos(baseAngle + 0.4);
      const footY = Math.sin(baseAngle) * reach + stride * Math.sin(baseAngle + 0.4);
      const footZ = -0.025 + lift;

      tmpTarget.set(footX, footY, footZ);
      tmpKnee.set(
        (coxaX + footX) * 0.48,
        (coxaY + footY) * 0.48,
        0.13 + lift * 0.8 + (aiPhase === 'thinking' ? Math.sin(t * 5 + l) * 0.015 : 0)
      );

      // Build 7 joint points (6 segments) with steep tarsus grip angle at the tip
      for (let s = 0; s < SEGMENTS_PER_LEG; s++) {
        const u0 = s / SEGMENTS_PER_LEG;
        const u1 = (s + 1) / SEGMENTS_PER_LEG;

        const evalJoint = (u: number, out: THREE.Vector3) => {
          if (u < 0.45) {
            const k = u / 0.45;
            out.set(
              coxaX + (tmpKnee.x - coxaX) * k,
              coxaY + (tmpKnee.y - coxaY) * k,
              tmpKnee.z * Math.sin(k * Math.PI * 0.5)
            );
          } else if (u < 0.85) {
            const k = (u - 0.45) / 0.4;
            out.set(
              tmpKnee.x + (tmpTarget.x - tmpKnee.x) * k,
              tmpKnee.y + (tmpTarget.y - tmpKnee.y) * k,
              tmpKnee.z + (0.018 - tmpKnee.z) * k
            );
          } else {
            // Steep tarsus hook gripping the silk thread
            const k = (u - 0.85) / 0.15;
            out.set(
              tmpTarget.x + Math.cos(baseAngle) * 0.015 * k,
              tmpTarget.y + Math.sin(baseAngle) * 0.015 * k,
              0.018 + (tmpTarget.z - 0.018) * k
            );
          }
        };

        evalJoint(u0, tmpStart);
        evalJoint(u1, tmpEnd);

        const mesh = segRefs.current[l][s];
        if (!mesh) continue;
        tmpMid.addVectors(tmpStart, tmpEnd).multiplyScalar(0.5);
        tmpDir.subVectors(tmpEnd, tmpStart);
        const len = tmpDir.length() || 0.001;
        mesh.position.copy(tmpMid);
        mesh.scale.set(1, len, 1);
        mesh.quaternion.setFromUnitVectors(upVec, tmpDir.normalize());
      }
    }
  });

  return (
    <group ref={rootRef}>
      {/* Cephalothorax */}
      <mesh position={[0, 0.035, 0]} material={bodyMat}>
        <sphereGeometry args={[0.042, 14, 14]} />
      </mesh>
      {/* Abdomen with garden orb-weaver cross marking */}
      <mesh position={[0, -0.055, 0.015]} scale={[0.92, 1.25, 0.85]} material={bodyMat}>
        <sphereGeometry args={[0.068, 16, 16]} />
      </mesh>
      <mesh position={[0, -0.055, 0.068]} material={accentMat}>
        <boxGeometry args={[0.016, 0.065, 0.01]} />
      </mesh>
      <mesh position={[0, -0.042, 0.068]} material={accentMat}>
        <boxGeometry args={[0.048, 0.014, 0.01]} />
      </mesh>
      {/* 8 Articulated 6-Segment Legs */}
      {Array.from({ length: LEG_COUNT }, (_, l) => (
        <group key={l}>
          {Array.from({ length: SEGMENTS_PER_LEG }, (__, s) => (
            <mesh
              key={s}
              ref={(el) => {
                segRefs.current[l][s] = el;
              }}
              material={s % 2 === 0 ? bodyMat : accentMat}
            >
              <cylinderGeometry args={[0.0055 - s * 0.0006, 0.0065 - s * 0.0006, 1, 6]} />
            </mesh>
          ))}
        </group>
      ))}
    </group>
  );
}
