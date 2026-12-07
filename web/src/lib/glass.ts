import type { GlassOptics } from '@/components/liquid-glass'

/**
 * Clear glass on #000: almost no tint, so interiors stay black; the material shows as a lit
 * rim, a bright line inside it and the bend of whatever scrolls underneath.
 */
export const CLEAR_ON_BLACK: GlassOptics = {
  tintColor: '#000000',
  borderColor: '#ffffff',
  borderAlpha: 0.34,
  borderWidth: 1,
  outlineAlpha: 0,
  light: 0.55,
  rim: 1.1,
  rimWidth: 0.8,
  refraction: 1.4,
  dispersion: 0.06,
  saturation: 1.3,
}

/** Bars that content scrolls under (top bar): frosted enough that text behind never competes. */
export const FROSTED_BAR = { tint: 0.62, blur: 14 } as const
