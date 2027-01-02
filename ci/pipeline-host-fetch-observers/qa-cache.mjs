import fs from "node:fs";
const scratch = process.env.TMPDIR;
if (typeof scratch !== "string" || !/^\/tmp\/jbravo-qa-[0-9a-f]{64}$/.test(scratch)
    || scratch.length !== 79 || process.env.HOME !== scratch
    || process.cwd() !== "/project/frontend"
    || process.env.CI !== "1" || process.env.NODE_DISABLE_COMPILE_CACHE !== "1") {
  throw new Error("HOLD_QA_CACHE_CONTEXT");
}
// Strictly observational markers: fixed private scratch names, no replacement,
// errors ignored, no effect on imported config or original exception.
function observe(name,text){
 let fd;
 try{const b=Buffer.from(text,"ascii");fd=fs.openSync(scratch+"/"+name,fs.constants.O_WRONLY|fs.constants.O_CREAT|fs.constants.O_EXCL|fs.constants.O_NOFOLLOW,0o600);if(fs.writeSync(fd,b,0,b.length)===b.length)fs.fsyncSync(fd);}catch{}finally{if(fd!==undefined)try{fs.closeSync(fd);}catch{}}
}
observe("config-entry.ok","EXACT_CONFIG_WRAPPER_ENTERED\n");
const { default: original } = await import("/project/frontend/vite.config.ts");
observe("config-return.ok","EXACT_ORIGINAL_CONFIG_IMPORT_RETURNED\n");
function numericLoopbackConfig(original, scratch) {
  if (original === null || typeof original !== "object"
      || Object.getPrototypeOf(original) !== Object.prototype
      || Reflect.ownKeys(original).length !== 4
      || !["base", "plugins", "server", "build"].every((key) => {
        const desc = Object.getOwnPropertyDescriptor(original, key);
        return desc !== undefined && desc.enumerable === true && "value" in desc;
      })) {
    throw new Error("HOLD_QA_CONFIG_SHAPE");
  }
  const server = original.server;
  const proxy = server !== null && typeof server === "object"
    ? Object.getOwnPropertyDescriptor(server, "proxy") : undefined;
  if (server === null || typeof server !== "object"
      || Object.getPrototypeOf(server) !== Object.prototype
      || Reflect.ownKeys(server).length !== 1
      || proxy === undefined || proxy.enumerable !== true || !("value" in proxy)) {
    throw new Error("HOLD_QA_CONFIG_SHAPE");
  }
  return { ...original, server: { ...server, host: "127.0.0.1" }, cacheDir: scratch + "/vite-cache" };
}
export default numericLoopbackConfig(original, scratch);
