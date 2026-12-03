import 'dotenv/config';
import { loadAppEnv } from './config/env.js';
import { buildApp, createDefaultServices } from './interfaces/http/server.js';

async function bootstrap() {
  const env = loadAppEnv();
  const services = createDefaultServices(env);
  const app = await buildApp(services);

  try {
    await app.listen({ port: env.PORT, host: env.HOST });
    app.log.info(`Nexus RAG API listening on http://${env.HOST}:${env.PORT}`);
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }
}

void bootstrap();
