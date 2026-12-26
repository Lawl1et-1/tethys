import * as dev from "react/jsx-dev-runtime";
import { translated } from "./translated";

export type { JSX } from "react/jsx-runtime";
export const Fragment = dev.Fragment;
type Dev = (type: unknown, props: unknown, ...rest: unknown[]) => unknown;
const make = (dev as unknown as { jsxDEV: Dev }).jsxDEV;
export const jsxDEV: Dev = (type, props, ...rest) => make(type, translated(type, props), ...rest);
