/** The runtime of React, translating texts on their way to the page. */
import * as base from "react/jsx-runtime";
import type { ElementType, Key } from "react";
import { t } from "./index";

export { Fragment } from "react/jsx-runtime";
export type { JSX } from "react/jsx-runtime";

const spoken = ["aria-label", "title", "placeholder", "alt"];
type Props = Record<string, unknown>;

export function translated(type: ElementType, props: Props): Props {
  const { children } = props;
  let result = props;
  if (typeof children === "string") result = { ...props, children: t(children) };
  else if (Array.isArray(children) && children.some(c => typeof c === "string"))
    result = { ...props, children: children.map(c => typeof c === "string" ? t(c) : c) };
  if (typeof type === "string") for (const name of spoken) {
    const value = result[name];
    if (typeof value === "string") result = { ...result, [name]: t(value) };
  }
  return result;
}

export const jsx = (type: ElementType, props: Props, key?: Key) => base.jsx(type, translated(type, props), key);
export const jsxs = (type: ElementType, props: Props, key?: Key) => base.jsxs(type, translated(type, props), key);
