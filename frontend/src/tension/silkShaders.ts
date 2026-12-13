import * as THREE from 'three';

/** Sky dome gradient shader for blurred garden atmosphere. */
export function createSkyDomeMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uTop: { value: new THREE.Color('#050812') },
      uHorizon: { value: new THREE.Color('#14203b') },
      uBottom: { value: new THREE.Color('#04060c') },
      uSunDir: { value: new THREE.Vector3(-0.4, 0.6, -0.6).normalize() },
      uSunColor: { value: new THREE.Color('#c9dcff') },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uTop;
      uniform vec3 uHorizon;
      uniform vec3 uBottom;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      varying vec3 vDir;
      void main() {
        float h = vDir.y;
        vec3 col = h >= 0.0
          ? mix(uHorizon, uTop, pow(clamp(h, 0.0, 1.0), 0.65))
          : mix(uHorizon, uBottom, pow(clamp(-h, 0.0, 1.0), 0.7));
        float sunGlow = pow(max(dot(normalize(vDir), normalize(uSunDir)), 0.0), 14.0);
        col += uSunColor * sunGlow * 0.45;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/** Anisotropic silk thread shader with subtle rainbow iridescence & edge softness. */
export function createSilkMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color('#f4e6d2') },
      uSunDir: { value: new THREE.Vector3(0.5, 0.6, -0.5).normalize() },
      uIridescence: { value: 0.6 },
      uTime: { value: 0 },
      uAiEnergy: { value: 0 },
    },
    vertexShader: /* glsl */ `
      attribute float aSide;
      attribute float aKind;
      varying float vSide;
      varying float vKind;
      varying vec3 vWorldPos;
      varying vec3 vViewDir;
      void main() {
        vSide = aSide;
        vKind = aKind;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vViewDir = normalize(cameraPosition - wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform vec3 uSunDir;
      uniform float uIridescence;
      uniform float uTime;
      uniform float uAiEnergy;
      varying float vSide;
      varying float vKind;
      varying vec3 vWorldPos;
      varying vec3 vViewDir;
      void main() {
        float edge = 1.0 - abs(vSide * 2.0 - 1.0);
        float alpha = smoothstep(0.0, 0.7, edge) * (0.58 + vKind * 0.28 + uAiEnergy * 0.2);
        float sheen = pow(max(dot(vViewDir, normalize(uSunDir)), 0.0), 3.0);
        vec3 rainbow = 0.5 + 0.5 * cos(6.2831 * (vWorldPos.x * 0.35 + vWorldPos.y * 0.35 + uTime * 0.08 + vec3(0.0, 0.33, 0.67)));
        vec3 col = mix(uColor, rainbow, uIridescence * 0.35) + uColor * sheen * 0.55 + vec3(1.0, 0.72, 0.54) * uAiEnergy * 0.35;
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.95));
      }
    `,
  });
}

/** Instanced dew bead shader acting as a refractive ball lens inverting the backdrop. */
export function createDewMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    uniforms: {
      uSkyTop: { value: new THREE.Color('#161b29') },
      uSkyBottom: { value: new THREE.Color('#0d130f') },
      uSunColor: { value: new THREE.Color('#f6c27a') },
      uSunDir: { value: new THREE.Vector3(0.5, 0.6, -0.5).normalize() },
      uAiEnergy: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      void main() {
        vec4 wp = modelMatrix * instanceMatrix * vec4(position, 1.0);
        vNormalW = normalize(mat3(modelMatrix * instanceMatrix) * normal);
        vViewDir = normalize(cameraPosition - wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSkyTop;
      uniform vec3 uSkyBottom;
      uniform vec3 uSunColor;
      uniform vec3 uSunDir;
      uniform float uAiEnergy;
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(vViewDir);
        // Ball-lens inversion: refract ray flips vertical sample
        vec3 refr = refract(-V, N, 0.75);
        float invY = clamp(-refr.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 envCol = mix(uSkyBottom, uSkyTop, invY);
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2);
        vec3 H = normalize(normalize(uSunDir) + V);
        float spec = pow(max(dot(N, H), 0.0), 48.0);
        vec3 col = envCol * 1.15 + uSunColor * (fresnel * 0.75 + spec * 1.6 + uAiEnergy * 0.3);
        gl_FragColor = vec4(col, 0.78 + fresnel * 0.22);
      }
    `,
  });
}

/** Backlit translucent shader-drawn leaf material. */
export function createLeafMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      uBaseColor: { value: new THREE.Color('#27472c') },
      uBacklightColor: { value: new THREE.Color('#a6d46a') },
      uSunDir: { value: new THREE.Vector3(0.5, 0.6, -0.5).normalize() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vNormalW = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform vec3 uBacklightColor;
      uniform vec3 uSunDir;
      varying vec3 vNormalW;
      varying vec3 vViewDir;
      varying vec2 vUv;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 L = normalize(uSunDir);
        float front = max(dot(N, L), 0.0);
        float sss = pow(max(dot(-vViewDir, L), 0.0), 2.5) * 0.85;
        float vein = smoothstep(0.03, 0.0, abs(vUv.x - 0.5)) * 0.25;
        vec3 col = uBaseColor * (0.35 + front * 0.7) + uBacklightColor * (sss + vein);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}
