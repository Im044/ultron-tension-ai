import * as THREE from 'three';

export type WeatherPresetId = 'dawn' | 'golden' | 'storm' | 'moonlit';

export interface WeatherPreset {
  readonly id: WeatherPresetId;
  readonly label: string;
  readonly swatchA: string;
  readonly swatchB: string;
  readonly skyTop: string;
  readonly skyHorizon: string;
  readonly skyBottom: string;
  readonly fogColor: string;
  readonly fogDensity: number;
  readonly sunColor: string;
  readonly sunIntensity: number;
  readonly sunPos: readonly [number, number, number];
  readonly ambientColor: string;
  readonly ambientIntensity: number;
  readonly silkColor: string;
  readonly iridescence: number;
  readonly particleColor: string;
  readonly spiderPrimary: string;
  readonly spiderAccent: string;
  readonly rainMode: boolean;
}

export const WEATHER_PRESETS: Record<WeatherPresetId, WeatherPreset> = {
  dawn: {
    id: 'dawn',
    label: 'Dawn',
    swatchA: 'rgb(246, 194, 122)',
    swatchB: 'rgb(122, 154, 74)',
    skyTop: '#161b29',
    skyHorizon: '#4e3b38',
    skyBottom: '#0d130f',
    fogColor: '#1e1d24',
    fogDensity: 0.045,
    sunColor: '#f6c27a',
    sunIntensity: 2.2,
    sunPos: [6, 4.5, -5],
    ambientColor: '#7a9a4a',
    ambientIntensity: 0.85,
    silkColor: '#f4e6d2',
    iridescence: 0.55,
    particleColor: '#f6c27a',
    spiderPrimary: '#5c3c24',
    spiderAccent: '#d99a5b',
    rainMode: false,
  },
  golden: {
    id: 'golden',
    label: 'Golden silk',
    swatchA: 'rgb(232, 185, 44)',
    swatchB: 'rgb(31, 90, 58)',
    skyTop: '#1c2418',
    skyHorizon: '#5a431c',
    skyBottom: '#0d1911',
    fogColor: '#231f13',
    fogDensity: 0.032,
    sunColor: '#e8b92c',
    sunIntensity: 2.8,
    sunPos: [-5.5, 5.2, -4.5],
    ambientColor: '#2e6b46',
    ambientIntensity: 0.95,
    silkColor: '#ffe49e',
    iridescence: 0.8,
    particleColor: '#ffd86b',
    spiderPrimary: '#245937',
    spiderAccent: '#e8e4d8',
    rainMode: false,
  },
  storm: {
    id: 'storm',
    label: 'Storm',
    swatchA: 'rgb(59, 74, 82)',
    swatchB: 'rgb(159, 193, 201)',
    skyTop: '#0d1217',
    skyHorizon: '#2a363d',
    skyBottom: '#080b0e',
    fogColor: '#161e24',
    fogDensity: 0.06,
    sunColor: '#9fc1c9',
    sunIntensity: 1.5,
    sunPos: [3, 6.5, -3],
    ambientColor: '#3b4a52',
    ambientIntensity: 0.75,
    silkColor: '#cfe1e6',
    iridescence: 0.35,
    particleColor: '#9fc1c9',
    spiderPrimary: '#3f342d',
    spiderAccent: '#a89f96',
    rainMode: true,
  },
  moonlit: {
    id: 'moonlit',
    label: 'Moonlit',
    swatchA: 'rgb(27, 42, 74)',
    swatchB: 'rgb(201, 220, 255)',
    skyTop: '#050812',
    skyHorizon: '#14203b',
    skyBottom: '#04060c',
    fogColor: '#090e1a',
    fogDensity: 0.04,
    sunColor: '#c9dcff',
    sunIntensity: 1.85,
    sunPos: [-4, 6.8, -6],
    ambientColor: '#1b2a4a',
    ambientIntensity: 0.65,
    silkColor: '#dbe8ff',
    iridescence: 0.45,
    particleColor: '#8df5a6',
    spiderPrimary: '#1a1e29',
    spiderAccent: '#b8c7e0',
    rainMode: false,
  },
};

/** Map local system hour to circadian preset: Dawn (5-11), Golden (12-16), Storm/Dusk (17-20), Moonlit (21-4). */
export function getCircadianPreset(date: Date = new Date()): WeatherPresetId {
  const hour = date.getHours();
  if (hour >= 5 && hour < 12) return 'dawn';
  if (hour >= 12 && hour < 17) return 'golden';
  if (hour >= 17 && hour < 21) return 'storm';
  return 'moonlit';
}

export interface LiveWeatherState {
  skyTop: THREE.Color;
  skyHorizon: THREE.Color;
  skyBottom: THREE.Color;
  fogColor: THREE.Color;
  fogDensity: number;
  sunColor: THREE.Color;
  sunIntensity: number;
  sunPos: THREE.Vector3;
  ambientColor: THREE.Color;
  ambientIntensity: number;
  silkColor: THREE.Color;
  iridescence: number;
  particleColor: THREE.Color;
  spiderPrimary: THREE.Color;
  spiderAccent: THREE.Color;
}

export function createLiveWeatherState(presetId: WeatherPresetId): LiveWeatherState {
  const p = WEATHER_PRESETS[presetId];
  return {
    skyTop: new THREE.Color(p.skyTop),
    skyHorizon: new THREE.Color(p.skyHorizon),
    skyBottom: new THREE.Color(p.skyBottom),
    fogColor: new THREE.Color(p.fogColor),
    fogDensity: p.fogDensity,
    sunColor: new THREE.Color(p.sunColor),
    sunIntensity: p.sunIntensity,
    sunPos: new THREE.Vector3(...p.sunPos),
    ambientColor: new THREE.Color(p.ambientColor),
    ambientIntensity: p.ambientIntensity,
    silkColor: new THREE.Color(p.silkColor),
    iridescence: p.iridescence,
    particleColor: new THREE.Color(p.particleColor),
    spiderPrimary: new THREE.Color(p.spiderPrimary),
    spiderAccent: new THREE.Color(p.spiderAccent),
  };
}

const _tmpColor = new THREE.Color();
const _tmpVec = new THREE.Vector3();

export function lerpWeatherState(live: LiveWeatherState, targetId: WeatherPresetId, alpha: number): void {
  const p = WEATHER_PRESETS[targetId];
  live.skyTop.lerp(_tmpColor.set(p.skyTop), alpha);
  live.skyHorizon.lerp(_tmpColor.set(p.skyHorizon), alpha);
  live.skyBottom.lerp(_tmpColor.set(p.skyBottom), alpha);
  live.fogColor.lerp(_tmpColor.set(p.fogColor), alpha);
  live.fogDensity += (p.fogDensity - live.fogDensity) * alpha;
  live.sunColor.lerp(_tmpColor.set(p.sunColor), alpha);
  live.sunIntensity += (p.sunIntensity - live.sunIntensity) * alpha;
  live.sunPos.lerp(_tmpVec.set(...p.sunPos), alpha);
  live.ambientColor.lerp(_tmpColor.set(p.ambientColor), alpha);
  live.ambientIntensity += (p.ambientIntensity - live.ambientIntensity) * alpha;
  live.silkColor.lerp(_tmpColor.set(p.silkColor), alpha);
  live.iridescence += (p.iridescence - live.iridescence) * alpha;
  live.particleColor.lerp(_tmpColor.set(p.particleColor), alpha);
  live.spiderPrimary.lerp(_tmpColor.set(p.spiderPrimary), alpha);
  live.spiderAccent.lerp(_tmpColor.set(p.spiderAccent), alpha);
}
