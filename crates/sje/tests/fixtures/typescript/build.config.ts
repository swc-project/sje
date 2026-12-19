import type { BuildOptions } from 'esbuild';
import { defineConfig } from './helpers.mts';

const target = 'es2022' as const;

export default defineConfig({
  entryPoints: ['src/index.ts'],
  target,
  minify: true,
  outdir: 'dist',
  format: 'esm',
} satisfies BuildOptions);
