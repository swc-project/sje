import { defaultPort } from "./defaults.ts";

interface Config {
  port: number;
}

export default { port: defaultPort } satisfies Config;
