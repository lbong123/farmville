import { prisma } from "./client";

async function test() {
  const count = await prisma.instagramAccount.count();
  console.log(`✅ Connected! Instagram accounts in DB: ${count}`);
  process.exit(0);
}

test().catch((e) => {
  console.error("❌ DB connection failed", e);
  process.exit(1);
});
