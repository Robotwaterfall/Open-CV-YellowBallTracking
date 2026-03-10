package ballTracking;

import java.util.ArrayList;
import java.util.List;

import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.highgui.HighGui;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;

public class BallTracker {
	
	static {
		System.loadLibrary(org.opencv.core.Core.NATIVE_LIBRARY_NAME);
    }

	public static void main(String[] args) {
		
		VideoCapture cap = new VideoCapture(1);
		
		if(!cap.isOpened()) {
			System.out.println("Error: Cant open camera");
			return;
		}
		
		Mat frame = new Mat();
		Mat hsv = new Mat();
	    Mat mask = new Mat();
	    Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));

	    
	
	    while (true) {
            if (!cap.read(frame) || frame.empty()) {
                System.out.println("Error: Cannot read frame");
                break;
            }
            
         // Convert BGR to HSV
            Imgproc.cvtColor(frame, hsv, Imgproc.COLOR_BGR2HSV);

            // Yellow range in HSV
            Scalar lowerYellow = new Scalar(20, 220, 220);
            Scalar upperYellow = new Scalar(35, 255, 255);

            // Threshold to get only yellow colors
            Core.inRange(hsv, lowerYellow, upperYellow, mask);

            Imgproc.erode(mask, mask, kernel, new Point(-1, -1), 1);
            Imgproc.dilate(mask, mask, kernel, new Point(-1, -1), 1);

            // Find contours
            List<MatOfPoint> contours = new ArrayList<>();
            Mat hierarchy = new Mat();
            Imgproc.findContours(mask.clone(), contours, hierarchy,
                    Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

            if (!contours.isEmpty()) {
                // Find largest contour by area
                double maxArea = 0;
                MatOfPoint largest = null;
                for (MatOfPoint c : contours) {
                    double area = Imgproc.contourArea(c);
                    if (area > maxArea) {
                        maxArea = area;
                        largest = c;
                    }
                }

                for (MatOfPoint c : contours) {
                    double area = Imgproc.contourArea(c);
                    if (area < 40) { // tune this to ignore tiny noise
                        continue;
                    }

                    MatOfPoint2f c2f = new MatOfPoint2f(c.toArray());
                    Point center = new Point();
                    float[] radius = new float[1];
                    Imgproc.minEnclosingCircle(c2f, center, radius);
                    
            	    
            	    int frameW = frame.width();
            	    int frameH = frame.height();
            	    
            	    double cx = frameW / 2.0;
            	    double cy = frameH / 2.0 + 160;
            	    
            	    double hotW = frameW;
            	    double hotH = 90;
 
            	    boolean inHotZone = center.x > cx - hotW && center.x < cx + hotW &&
            	    		center.y > cy - hotH && center.y < cy + hotH;
            	    		
            	    		Point p1 = new Point(cx - hotW, cy - hotH);
            	            Point p2 = new Point(cx + hotW, cy + hotH);
            	            Imgproc.rectangle(frame, p1, p2, new Scalar(255, 0, 0), 2); // blue box

                    if (radius[0] > 10) {
                    	 Scalar color = inHotZone ? new Scalar(0, 0, 255)  // red when inside
                                 : new Scalar(0, 255, 0); // green when outside

                    	 Imgproc.circle(frame, center, (int) radius[0], color, 2);
                    	 Imgproc.circle(frame, center, 5, new Scalar(255, 255, 255), -1);

                    	 if (inHotZone) {
                    		 System.out.println("HOT Ball: " + (int) center.x + ", " + (int) center.y);
                    	 }
                    }
                }
                
           

            }

            // Show frames
            HighGui.imshow("Ball Tracker", frame);
            HighGui.imshow("Mask Frame", mask);

            // Exit on 'q'
            int key = HighGui.waitKey(1);
            if (key == 'q' || key == 'Q') {
                break;
            }
        }

        cap.release();
        HighGui.destroyAllWindows();

	}

}
