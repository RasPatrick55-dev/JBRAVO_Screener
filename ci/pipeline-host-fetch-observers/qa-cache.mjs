const scratch = process.env.TMPDIR;
if (typeof scratch !== "string" || !/^\/tmp\/jbravo-qa-[0-9a-f]{64}$/.test(scratch)
    || scratch.length !== 79 || process.env.HOME !== scratch
    || process.cwd() !== "/project/frontend"
    || process.env.CI !== "1" || process.env.NODE_DISABLE_COMPILE_CACHE !== "1") {
  throw new Error("HOLD_QA_CACHE_CONTEXT");
}
const { default: original } = await import("/project/frontend/vite.config.ts");
if (original === null || typeof original !== "object"
    || Object.getPrototypeOf(original) !== Object.prototype
    || Reflect.ownKeys(original).length !== 4
    || !["base", "plugins", "server", "build"].every((key) => {
      const desc = Object.getOwnPropertyDescriptor(original, key);
      return desc !== undefined && desc.enumerable === true && "value" in desc;
    })) {
  throw new Error("HOLD_QA_CONFIG_SHAPE");
}
export default { ...original, cacheDir: scratch + "/vite-cache" };
