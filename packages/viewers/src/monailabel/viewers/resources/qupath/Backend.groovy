/*
Copyright (c) MONAI Consortium
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package org.monailabel.qupath

import com.google.gson.GsonBuilder
import com.google.gson.ToNumberPolicy
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.time.Duration
import java.security.KeyStore
import java.security.cert.CertificateFactory
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManagerFactory

/** Session credentials are read once from a private file and never logged. */
class Backend {
    static final json = new GsonBuilder().setObjectToNumberStrategy(ToNumberPolicy.LONG_OR_DOUBLE).create()
    final Map settings
    /** Says the cell types of the objects a mask was made from. The panel sets it; without it none are stated. */
    Closure cellTypes
    /** The person's time and edits on the open sample. The panel sets it; without it a saved mask states neither. */
    CorrectionTime effort
    private final SSLContext tls
    private final HttpClient reads

    Backend() {
        def location = System.getenv('MONAILABEL_VIEWER_SESSION')
        if (!location) throw new IllegalStateException('Open a sample in QuPath from the MONAI Label web page.')
        def file = Path.of(location)
        settings = (Map)json.fromJson(Files.readString(file), Map)
        Files.delete(file)
        if (settings.ca_certificate) {
            def certificate = CertificateFactory.getInstance('X.509').generateCertificate(
                new ByteArrayInputStream(settings.ca_certificate.getBytes('UTF-8')))
            def store = KeyStore.getInstance(KeyStore.getDefaultType())
            store.load(null, null)
            store.setCertificateEntry('monailabel', certificate)
            def trust = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm())
            trust.init(store)
            def context = SSLContext.getInstance('TLS')
            context.init(null, trust.trustManagers, null)
            tls = context
        } else {
            tls = SSLContext.getDefault()
        }
        reads = newClient()
    }

    private HttpClient newClient() {
        return HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(20)).sslContext(tls).build()
    }

    /** A request that saves a mask of a whole ordinary image, alone or by region. A slide's regions have requests of their own. */
    static boolean savesMask(String path) {
        path ==~ /\/api\/assets\/[^\/?]+\/(review-mask|review-complete|inspections|region-submissions)(\?.*)?/
    }
    /** The JSON parts of such a request with the cell types: in the metadata of a submission by region, else as a part of their own. */
    static Map stated(Map parts, List cells) {
        parts.metadata != null ? parts + [metadata: (Map)parts.metadata + [cell_types: cells]] : parts + [cell_types: cells]
    }
    /**
     * Where a request that saves the mask of a whole image states the time and the edits it took:
     * in its address, or in the JSON header that carries its other statements. That JSON stays as
     * its sender wrote it, with the decision it names. A submission by region states neither.
     */
    static List placed(String path, Map headers, Map numbers) {
        def route = path =~ /\/api\/assets\/[^\/?]+\/(review-mask|review-complete|inspections)(\?.*)?/
        if (!route.matches()) return [path, headers]
        if (route.group(1) == 'review-mask')
            return [path + (route.group(2) ? '&' : '?') + numbers.collect { name, value -> name + '=' + value }.join('&'), headers]
        String name = route.group(1) == 'inspections' ? 'X-Edit' : 'X-MONAILABEL-REVIEW'
        String written = headers[name] ?: '{}'
        String stated = written.substring(0, written.lastIndexOf('}'))
        [path, headers + [(name): stated + (stated.endsWith('{') ? '' : ',') + numbers.collect { key, value -> '"' + key + '":' + value }.join(',') + '}']]
    }
    /** Send what saves a mask with the time and the edits it took. Saved, both start again; a refusal keeps them. */
    static Object timed(CorrectionTime effort, String path, Map headers, Closure send) {
        def (String to, Map stating) = placed(path, headers, effort.report())
        def saved = send(to, stating)
        effort.submitted()
        saved
    }
    /** Whether the server takes a submission of this sample, based on this revision, that names the proposal. */
    static boolean stands(Object proposal, String assetId, long revision) {
        proposal instanceof Map && proposal.asset_id == assetId && proposal.status == 'pending' &&
            proposal.base_revision instanceof Number && (proposal.base_revision as long) == revision
    }
    /**
     * The proposal that a submission may name: the one given while the server still takes it, and none otherwise.
     * One that came back with a draft may have been decided since, and a mask that names such a one is refused.
     * `ask` reads a proposal from the server. What it could not ask about is not sent either way.
     */
    static String standing(String proposalId, String assetId, long revision, Closure ask) {
        if (!proposalId) return null
        def found
        try { found = ask(proposalId) }
        catch (HttpFailure failure) {
            // It is gone, or it is another person's preview of a refinement.
            if (failure.status == 403 || failure.status == 404) return null
            throw failure
        }
        stands(found, assetId, revision) ? proposalId : null
    }
    /** The same for a sample, or for a region of a slide with the revision of that region. */
    String standingProposal(String proposalId, Map sample) {
        standing(proposalId, (String)sample.id, sample.revision as long) { String id ->
            request('/api/proposals/' + URLEncoder.encode(id, 'UTF-8'))
        }
    }
    Object request(String path, Object body = null, boolean binary = false, Map extraHeaders = [:]) {
        // A mask sent as the whole body would state no cell types, and the server would keep the earlier ones.
        if (body instanceof byte[] && !binary && cellTypes != null && savesMask(path) && !extraHeaders.containsKey('Content-Type'))
            return multipart(path, [:], (byte[])body, extraHeaders)
        if (effort != null && body instanceof byte[] && savesMask(path))
            return timed(effort, path, extraHeaders) { String to, Map headers -> send(to, body, binary, headers) }
        send(path, body, binary, extraHeaders)
    }
    private Object send(String path, Object body, boolean binary, Map extraHeaders) {
        def builder = HttpRequest.newBuilder(URI.create(settings.url + path))
            .timeout(Duration.ofSeconds(180))
            .header('Authorization', 'Bearer ' + settings.token)
        extraHeaders.each { name, value -> builder.header(name, value) }
        if (body != null) {
            byte[] bytes = body instanceof byte[] ? (byte[])body : json.toJson(body).getBytes('UTF-8')
            if (!extraHeaders.containsKey('Content-Type'))
                builder.header('Content-Type', body instanceof byte[] ? 'application/octet-stream' : 'application/json')
            builder.POST(HttpRequest.BodyPublishers.ofByteArray(bytes))
        } else builder.GET()
        // A long edit or training run can outlive the server's idle connection.
        // Pool reads only. Send each mutation once on its own connection.
        def request = builder.build()
        def handler = HttpResponse.BodyHandlers.ofByteArray()
        def response = body == null ? reads.send(request, handler) :
            newClient().withCloseable { client -> client.send(request, handler) }
        if (response.statusCode() >= 400) {
            def text = new String(response.body(), 'UTF-8')
            try { text = json.fromJson(text, Map).detail.toString() } catch (Exception ignored) {}
            throw new HttpFailure(text, response.statusCode())
        }
        return binary ? response.body() : json.fromJson(new String(response.body(), 'UTF-8'), Object)
    }
    Object submitRegions(String assetId, Map metadata, byte[] mask) {
        return multipart('/api/assets/' + assetId + '/region-submissions', [metadata: metadata], mask)
    }
    /** A region of a whole slide; `mask` holds the pixels of that region only. */
    Object submitSlideRegion(String assetId, Map metadata, byte[] mask) {
        return multipart('/api/assets/' + assetId + '/slide/region-submissions', [metadata: metadata], mask)
    }
    /** A reviewer's label map of a submitted region of a slide, accepted as corrected; `mask` holds that region only. */
    Object correctSlideRegion(String unitId, Map metadata, byte[] mask) {
        return multipart('/api/review-units/' + unitId + '/review-complete', [metadata: metadata], mask)
    }
    /** The body of a request with JSON parts, in their order, and the mask as its last part. */
    static byte[] form(String boundary, Map parts, byte[] mask) {
        def body = new ByteArrayOutputStream()
        parts.each { name, value ->
            body.write(('--' + boundary + '\r\nContent-Disposition: form-data; name="' + name + '"\r\n\r\n' + json.toJson(value) + '\r\n').getBytes('UTF-8'))
        }
        body.write(('--' + boundary +
            '\r\nContent-Disposition: form-data; name="mask"; filename="mask.bin"\r\nContent-Type: application/octet-stream\r\n\r\n').getBytes('UTF-8'))
        body.write(mask)
        body.write(('\r\n--' + boundary + '--\r\n').getBytes('UTF-8'))
        body.toByteArray()
    }
    private Object multipart(String path, Map parts, byte[] mask, Map headers = [:]) {
        if (cellTypes != null && savesMask(path)) parts = stated(parts, (List)cellTypes.call(mask))
        String boundary = 'monailabel-' + UUID.randomUUID().toString()
        return request(path, form(boundary, parts, mask), false,
            headers + ['Content-Type': 'multipart/form-data; boundary=' + boundary])
    }
}

/** A refused request. Its status tells a conflict from other failures. */
class HttpFailure extends IOException {
    final int status
    HttpFailure(String message, int status) { super(message); this.status = status }
}
