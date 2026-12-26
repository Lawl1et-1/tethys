import { Fragment, jsx as make, jsxs as many } from "react/jsx-runtime";
import { translated } from "./translated";

export type { JSX } from "react/jsx-runtime";
export { Fragment };
export const jsx: typeof make = (type, props, key) => make(type, translated(type, props), key);
export const jsxs: typeof many = (type, props, key) => many(type, translated(type, props), key);
