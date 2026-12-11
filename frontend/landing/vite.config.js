import { defineConfig } from 'vite';
export default defineConfig({base:'/welcome/', server:{proxy:{'/welcome/auth':'http://127.0.0.1:8000'}}});
