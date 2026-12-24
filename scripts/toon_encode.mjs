// Reads a JSON array of values on stdin, writes a JSON array of TOON texts.
// Every text is decoded and compared before it is written.
// Offline once installed: npm i @toon-format/toon@4.4.0
// Usage: node toon_encode.mjs <directory containing node_modules>
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { pathToFileURL } from "node:url";

const entry = resolve(process.argv[2] ?? ".", "node_modules/@toon-format/toon/dist/index.mjs");
const { encode, decode } = await import(pathToFileURL(entry).href);
const values = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(values.map((value) => {
  // A tab is the delimiter the TOON project recommends for fewer tokens; keep the shorter.
  const texts = [encode(value), encode(value, { delimiter: "\t" })];
  if (!texts.every((text) => isDeepStrictEqual(decode(text), value))) throw new Error("TOON round trip failed");
  return texts;
})));
