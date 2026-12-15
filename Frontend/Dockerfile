FROM node:16-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
ENV GENERATE_SOURCEMAP=false
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/build /usr/share/nginx/html
EXPOSE 3000
