import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(cleanup);
// jsdom has no canvas; drawing code must tolerate a missing context.
HTMLCanvasElement.prototype.getContext = (() => null) as never;
