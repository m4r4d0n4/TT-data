import * as base from "react/jsx-dev-runtime";
import type { ElementType, Key } from "react";
import { translated } from "./jsx-runtime";

export { Fragment } from "react/jsx-runtime";
export type { JSX } from "react/jsx-runtime";

export const jsxDEV = (type: ElementType, props: Record<string, unknown>, key: Key | undefined,
  fixed: boolean, source?: base.JSXSource, self?: unknown) =>
  base.jsxDEV(type, translated(type, props), key, fixed, source, self);
